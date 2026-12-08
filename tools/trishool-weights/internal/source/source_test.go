package source

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

const commit = "0123456789abcdef0123456789abcdef01234567"

func fakeHF(t *testing.T, token string, seen *[]string) *httptest.Server {
	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		*seen = append(*seen, r.URL.Path+" auth="+r.Header.Get("Authorization"))
		if token != "" && r.Header.Get("Authorization") != "Bearer "+token {
			w.WriteHeader(401)
			return
		}
		switch {
		case r.URL.Path == "/api/models/acme/m/tree/"+commit && r.URL.Query().Get("cursor") == "":
			w.Header().Set("Link", "<"+srv.URL+"/api/models/acme/m/tree/"+commit+"?recursive=true&cursor=2>; rel=\"next\"")
			json.NewEncoder(w).Encode([]map[string]any{
				{"type": "file", "path": ".gitattributes", "size": 10},
				{"type": "directory", "path": "sub"},
				{"type": "file", "path": "config.json", "size": 5},
			})
		case r.URL.Path == "/api/models/acme/m/tree/"+commit:
			json.NewEncoder(w).Encode([]map[string]any{
				{"type": "file", "path": "sub/model.safetensors", "size": 130, "lfs": map[string]any{"oid": strings.Repeat("ab", 32), "size": 4000}},
			})
		case r.URL.Path == "/acme/m/resolve/"+commit+"/config.json":
			io.WriteString(w, "hello")
		default:
			w.WriteHeader(404)
		}
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestTheTreeIsReadAcrossPagesWithPublishedLFSHashes(t *testing.T) {
	var seen []string
	srv := fakeHF(t, "", &seen)
	src, _ := Parse("acme/m@"+commit, srv.Client(), srv.URL, "")

	entries, err := src.List(context.Background())

	want := []Entry{{Path: "config.json", Size: 5}, {Path: "sub/model.safetensors", Size: 4000, SHA256: strings.Repeat("ab", 32)}}
	if err != nil || len(entries) != 2 || entries[0] != want[0] || entries[1] != want[1] {
		t.Fatalf("got %+v err %v", entries, err)
	}
}

func TestAPrivateRepoSendsTheToken(t *testing.T) {
	var seen []string
	srv := fakeHF(t, "hf_secret", &seen)
	src, _ := Parse("acme/m@"+commit, srv.Client(), srv.URL, "hf_secret")

	rc, err := src.Open(context.Background(), "config.json")

	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(rc)
	if string(body) != "hello" {
		t.Fatalf("got %q", body)
	}
}

func TestAnErrorNeverCarriesTheToken(t *testing.T) {
	var seen []string
	srv := fakeHF(t, "hf_secret", &seen)
	src, _ := Parse("acme/m@"+commit, srv.Client(), srv.URL, "wrong_token")

	_, err := src.List(context.Background())

	if err == nil || strings.Contains(err.Error(), "wrong_token") {
		t.Fatalf("got %v", err)
	}
}

func TestFromMustBeAFolderOrAPinnedCommit(t *testing.T) {
	for _, from := range []string{"acme/m", "acme/m@main", "acme/m@" + strings.ToUpper(commit), "/no/such/dir"} {
		if _, err := Parse(from, http.DefaultClient, "https://huggingface.co", ""); err == nil {
			t.Fatalf("%q was accepted", from)
		}
	}
}
