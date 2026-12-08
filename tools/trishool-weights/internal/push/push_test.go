package push

import (
	"bytes"
	"context"
	"crypto/ecdh"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/gcs"
	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/gcs/gcstest"
	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/keywrap"
	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/merkle"
	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/platform"
	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/progress"
	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/source"
	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/wenc"
)

const adminKey = "trdk_test_admin_key_value"

// fakePlatform serves the four admin endpoints; the first link for `expire` points at a
// refusing path, so the tool has to ask for a new one.
type fakePlatform struct {
	mu         sync.Mutex
	store      *ecdh.PrivateKey
	gcs        *gcstest.Fake
	expire     string
	registered []platform.Registration
	renewed    []string
	alreadyReg bool // answer register with 409 upload_registered
	srv        *httptest.Server
}

func newPlatform(t *testing.T, g *gcstest.Fake) *fakePlatform {
	store, _ := ecdh.X25519().GenerateKey(rand.Reader)
	p := &fakePlatform{store: store, gcs: g}
	p.srv = httptest.NewServer(http.HandlerFunc(p.handle))
	t.Cleanup(p.srv.Close)
	return p
}

func (p *fakePlatform) link(path string, first bool) string {
	if first && path == p.expire {
		return p.gcs.Srv.URL + "/expired/" + path
	}
	return p.gcs.Srv.URL + "/start/" + path + "?X-Goog-Signature=sigsecret"
}

func (p *fakePlatform) handle(w http.ResponseWriter, r *http.Request) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if r.Header.Get("Authorization") != "Bearer "+adminKey {
		w.WriteHeader(401)
		return
	}
	switch {
	case r.URL.Path == "/admin/v1/weights/keystore-key":
		json.NewEncoder(w).Encode(platform.KeystoreKey{KID: "ks-1", PublicKey: base64.RawURLEncoding.EncodeToString(p.store.PublicKey().Bytes())})
	case r.URL.Path == "/admin/v1/weights/uploads":
		var in struct{ Files []platform.UploadFile }
		json.NewDecoder(r.Body).Decode(&in)
		out := platform.Uploads{ReleaseID: "rel-go-1", ExpiresAt: 1}
		for _, f := range in.Files {
			out.Uploads = append(out.Uploads, platform.Upload{Path: f.Path, URL: p.link(f.Path, true)})
		}
		json.NewEncoder(w).Encode(out)
	case strings.HasSuffix(r.URL.Path, "/urls"):
		var in struct{ Paths []string }
		json.NewDecoder(r.Body).Decode(&in)
		out := platform.Uploads{ReleaseID: "rel-go-1"}
		for _, path := range in.Paths {
			p.renewed = append(p.renewed, path)
			out.Uploads = append(out.Uploads, platform.Upload{Path: path, URL: p.link(path, false)})
		}
		json.NewEncoder(w).Encode(out)
	case strings.HasSuffix(r.URL.Path, "/register") && p.alreadyReg:
		w.WriteHeader(409)
		io.WriteString(w, `{"error":{"code":"upload_registered","message":"x"}}`)
	case strings.HasSuffix(r.URL.Path, "/register"):
		var reg platform.Registration
		json.NewDecoder(r.Body).Decode(&reg)
		p.registered = append(p.registered, reg)
		json.NewEncoder(w).Encode(platform.Registered{ReleaseID: "rel-go-1", FingerprintState: "published"})
	default:
		w.WriteHeader(404)
	}
}

func modelDir(t *testing.T) (string, map[string][]byte) {
	dir := t.TempDir()
	files := map[string][]byte{
		"config.json":                  []byte(`{"model_type":"tiny"}`),
		"model-00001.safetensors":      randomBytes(700_000),
		"sub/tokenizer.json":           []byte(`{"v":1}`),
		"empty.txt":                    {},
		".gitattributes":               []byte("*.bin filter=lfs"),
		".git/objects/should-not-push": []byte("x"),
	}
	for p, b := range files {
		full := filepath.Join(dir, p)
		os.MkdirAll(filepath.Dir(full), 0o755)
		os.WriteFile(full, b, 0o644)
	}
	delete(files, ".gitattributes")
	delete(files, ".git/objects/should-not-push")
	return dir, files
}

type rig struct {
	gcs   *gcstest.Fake
	plat  *fakePlatform
	opts  Options
	up    *gcs.Uploader
	out   *bytes.Buffer
	state string
}

func newRig(t *testing.T) *rig {
	g := gcstest.New()
	t.Cleanup(g.Srv.Close)
	out := &bytes.Buffer{}
	state := t.TempDir()
	return &rig{
		gcs:   g,
		plat:  newPlatform(t, g),
		out:   out,
		state: state,
		opts:  Options{ModelID: "m-1", ChunkSize: 1 << 20, Parallel: 3, StateDir: state, Progress: &progress.Reporter{Out: out, Label: "push"}},
		up:    &gcs.Uploader{HTTP: http.DefaultClient, ChunkBytes: gcs.Quantum, Retries: 4, Backoff: time.Millisecond, Sleep: func(time.Duration) {}},
	}
}

func (r *rig) client() *platform.Client {
	return &platform.Client{Base: r.plat.srv.URL, Key: adminKey, HTTP: http.DefaultClient}
}

func (r *rig) dataKey(t *testing.T) []byte {
	reg := r.plat.registered[len(r.plat.registered)-1]
	key, err := keywrap.Unwrap(reg.WrappedKey, r.plat.store, "rel-go-1")
	if err != nil {
		t.Fatal(err)
	}
	return key
}

func TestPushEncryptsUploadsAndRegistersARelease(t *testing.T) {
	r := newRig(t)
	dir, files := modelDir(t)
	r.gcs.DropEvery = 4

	res, err := Push(context.Background(), r.opts, &source.Local{Root: dir}, r.client(), r.up)

	if err != nil {
		t.Fatal(err)
	}
	if len(r.plat.registered) != 1 || res.ReleaseID != "rel-go-1" || res.Files != len(files) {
		t.Fatalf("result %+v", res)
	}
	reg := r.plat.registered[0]
	key := r.dataKey(t)
	leaves := []merkle.File{}
	for _, f := range reg.Manifest.Files {
		plain, err := wenc.Decrypt(r.gcs.Objects[f.Path], key, "rel-go-1", f.Path)
		if err != nil || !bytes.Equal(plain, files[f.Path]) {
			t.Fatalf("%s does not decrypt to the source", f.Path)
		}
		sum := sha256.Sum256(files[f.Path])
		if f.SHA256 != hex.EncodeToString(sum[:]) || f.Chunks != wenc.NumChunks(f.Size, 1<<20) {
			t.Fatalf("%s manifest entry wrong", f.Path)
		}
		leaves = append(leaves, merkle.File{Path: f.Path, Size: f.Size, SHA256: f.SHA256})
	}
	root, _ := merkle.Root(leaves)
	if reg.MerkleRoot != root || res.MerkleRoot != root || merkle.Validate(leaves) != nil {
		t.Fatal("root or order wrong")
	}
	if entries, _ := os.ReadDir(r.state); len(entries) != 0 {
		t.Fatal("the state file (it holds the data key) was left behind")
	}
}

// failingSource fails to open one file once: the run stops after the others were uploaded.
type failingSource struct {
	source.Source
	fail string
	once *sync.Once
}

func (f failingSource) Open(ctx context.Context, path string) (io.ReadCloser, error) {
	if path == f.fail {
		var failed bool
		f.once.Do(func() { failed = true })
		if failed {
			return nil, errors.New("disk hiccup")
		}
	}
	return f.Source.Open(ctx, path)
}

func TestAStoppedPushResumesWithoutUploadingFinishedFilesAgain(t *testing.T) {
	r := newRig(t)
	r.opts.Parallel = 1
	dir, files := modelDir(t)
	src := failingSource{&source.Local{Root: dir}, "sub/tokenizer.json", &sync.Once{}}

	_, first := Push(context.Background(), r.opts, src, r.client(), r.up)
	stateFiles, _ := filepath.Glob(filepath.Join(r.state, "*.json"))
	info, _ := os.Stat(stateFiles[0])
	putsAfterFirst := r.gcs.Puts
	_, second := Push(context.Background(), r.opts, src, r.client(), r.up)

	if first == nil || second != nil {
		t.Fatalf("first %v second %v", first, second)
	}
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("state file mode %v", info.Mode().Perm())
	}
	key := r.dataKey(t)
	for path, want := range files {
		if got, err := wenc.Decrypt(r.gcs.Objects[path], key, "rel-go-1", path); err != nil || !bytes.Equal(got, want) {
			t.Fatalf("%s wrong after resume", path)
		}
	}
	// Only the file that failed (and those after it) were sent in the second run.
	if r.gcs.Puts-putsAfterFirst > 2 {
		t.Fatalf("second run sent %d chunks", r.gcs.Puts-putsAfterFirst)
	}
}

func TestAnExpiredUploadLinkIsReplaced(t *testing.T) {
	r := newRig(t)
	r.plat.expire = "config.json"
	dir, _ := modelDir(t)

	_, err := Push(context.Background(), r.opts, &source.Local{Root: dir}, r.client(), r.up)

	if err != nil || len(r.plat.renewed) != 1 || r.plat.renewed[0] != "config.json" {
		t.Fatalf("err %v renewed %v", err, r.plat.renewed)
	}
}

type publishedSource struct{ source.Source }

func (p publishedSource) List(ctx context.Context) ([]source.Entry, error) {
	entries, err := p.Source.List(ctx)
	for i := range entries {
		if entries[i].Path == "config.json" {
			entries[i].SHA256 = strings.Repeat("0", 64) // what HF says, not what the bytes are
		}
	}
	return entries, err
}

func TestBytesThatDifferFromThePublishedHashAreRefused(t *testing.T) {
	r := newRig(t)
	dir, _ := modelDir(t)

	_, err := Push(context.Background(), r.opts, publishedSource{&source.Local{Root: dir}}, r.client(), r.up)

	if err == nil || !strings.Contains(err.Error(), "published SHA-256") || len(r.plat.registered) != 0 {
		t.Fatalf("got %v", err)
	}
}

func TestNoKeyLinkOrAdminKeyIsPrinted(t *testing.T) {
	r := newRig(t)
	dir, _ := modelDir(t)
	r.plat.expire = "config.json"
	r.opts.Progress.Start(time.Millisecond)

	res, err := Push(context.Background(), r.opts, &source.Local{Root: dir}, r.client(), r.up)
	r.opts.Progress.Stop()

	printed, _ := json.Marshal(res)
	text := r.out.String() + string(printed) + errString(err)
	key := hex.EncodeToString(r.dataKey(t))
	for _, secret := range []string{key, adminKey, "sigsecret", "/session/"} {
		if strings.Contains(text, secret) {
			t.Fatalf("printed a secret: %q", secret)
		}
	}
	if !strings.Contains(r.out.String(), "files") {
		t.Fatal("no progress output")
	}
}

func errString(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

func TestAWrongAdminKeyStopsBeforeAnyUpload(t *testing.T) {
	r := newRig(t)
	dir, _ := modelDir(t)
	c := r.client()
	c.Key = "wrong"

	_, err := Push(context.Background(), r.opts, &source.Local{Root: dir}, c, r.up)

	if err == nil || strings.Contains(err.Error(), "wrong") || r.gcs.Puts != 0 {
		t.Fatalf("got %v", err)
	}
}

func TestFingerprintGivesTheSameRootAsPush(t *testing.T) {
	r := newRig(t)
	dir, _ := modelDir(t)
	res, _ := Push(context.Background(), r.opts, &source.Local{Root: dir}, r.client(), r.up)

	files, root, err := Fingerprint(context.Background(), &source.Local{Root: dir}, 2, &progress.Reporter{})

	if err != nil || root != res.MerkleRoot || len(files) != res.Files {
		t.Fatalf("root %s vs %s err %v", root, res.MerkleRoot, err)
	}
}

func TestFingerprintUsesPublishedHashesWithoutReading(t *testing.T) {
	src := &countingSource{entries: []source.Entry{{Path: "a.safetensors", Size: 10, SHA256: strings.Repeat("ab", 32)}}}

	_, root, err := Fingerprint(context.Background(), src, 1, &progress.Reporter{})

	want, _ := merkle.Root([]merkle.File{{Path: "a.safetensors", Size: 10, SHA256: strings.Repeat("ab", 32)}})
	if err != nil || root != want || src.opened != 0 {
		t.Fatalf("root %s err %v opened %d", root, err, src.opened)
	}
}

type countingSource struct {
	entries []source.Entry
	opened  int
}

func (c *countingSource) Name() string { return "count" }
func (c *countingSource) List(context.Context) ([]source.Entry, error) {
	return c.entries, nil
}
func (c *countingSource) Open(context.Context, string) (io.ReadCloser, error) {
	c.opened++
	return io.NopCloser(bytes.NewReader(nil)), nil
}

// TestCrossOutput writes a pushed release for the Python cross-test (Go encrypts, Python
// decrypts) when TRISHOOL_CROSS_OUT names a folder. The key store key is a throwaway test key.
func TestCrossOutput(t *testing.T) {
	out := os.Getenv("TRISHOOL_CROSS_OUT")
	if out == "" {
		t.Skip("TRISHOOL_CROSS_OUT not set")
	}
	r := newRig(t)
	dir, files := modelDir(t)
	if _, err := Push(context.Background(), r.opts, &source.Local{Root: dir}, r.client(), r.up); err != nil {
		t.Fatal(err)
	}
	for path := range files {
		for _, sub := range []string{"plain", "wenc"} {
			os.MkdirAll(filepath.Dir(filepath.Join(out, sub, path)), 0o755)
		}
		os.WriteFile(filepath.Join(out, "plain", path), files[path], 0o644)
		os.WriteFile(filepath.Join(out, "wenc", path+".wenc"), r.gcs.Objects[path], 0o644)
	}
	reg, _ := json.MarshalIndent(map[string]any{
		"release_id":         "rel-go-1",
		"registration":       r.plat.registered[0],
		"keystore_private_x": base64.RawURLEncoding.EncodeToString(r.plat.store.Bytes()),
	}, "", "  ")
	os.WriteFile(filepath.Join(out, "release.json"), reg, 0o644)
}

// TestBenchPushLoopback: a full push of TRISHOOL_BENCH_FILE through the real uploader into the
// in-memory fake GCS over loopback HTTP (no internet). Reports MB/s; skipped unless set.
func TestBenchPushLoopback(t *testing.T) {
	file := os.Getenv("TRISHOOL_BENCH_FILE")
	if file == "" {
		t.Skip("TRISHOOL_BENCH_FILE not set")
	}
	r := newRig(t)
	r.opts.ChunkSize = wenc.DefaultChunkSize
	r.up.ChunkBytes = 16 << 20
	src := &benchSource{path: file}
	start := time.Now()

	res, err := Push(context.Background(), r.opts, src, r.client(), r.up)

	secs := time.Since(start).Seconds()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("push loopback: %d bytes in %.2f s = %.0f MB/s", res.Bytes, secs, float64(res.Bytes)/secs/1e6)
}

type benchSource struct{ path string }

func (b *benchSource) Name() string { return "bench" }
func (b *benchSource) List(context.Context) ([]source.Entry, error) {
	info, err := os.Stat(b.path)
	if err != nil {
		return nil, err
	}
	return []source.Entry{{Path: "model.bin", Size: info.Size()}}, nil
}
func (b *benchSource) Open(context.Context, string) (io.ReadCloser, error) { return os.Open(b.path) }

func TestARegistrationThatAlreadyHappenedFinishesTheRun(t *testing.T) {
	r := newRig(t)
	r.plat.alreadyReg = true
	dir, _ := modelDir(t)

	res, err := Push(context.Background(), r.opts, &source.Local{Root: dir}, r.client(), r.up)

	if err != nil || res.FingerprintState != "already_registered" {
		t.Fatalf("res %+v err %v", res, err)
	}
	if entries, _ := os.ReadDir(r.state); len(entries) != 0 {
		t.Fatal("the state file (it holds the data key) was left behind")
	}
}

func TestAnotherPlatformRefusalNamesItsCode(t *testing.T) {
	r := newRig(t)
	dir, _ := modelDir(t)
	c := r.client()
	c.Key = "wrong"

	_, err := Push(context.Background(), r.opts, &source.Local{Root: dir}, c, r.up)

	var refused *platform.Error
	if !errors.As(err, &refused) || refused.Status != 401 {
		t.Fatalf("got %v", err)
	}
}

func TestChunkSizeAndFileCountAreCheckedBeforeReading(t *testing.T) {
	r := newRig(t)
	dir, _ := modelDir(t)
	for _, size := range []int{1<<20 - 1, 1<<30 + 1} {
		r.opts.ChunkSize = size
		if _, err := Push(context.Background(), r.opts, &source.Local{Root: dir}, r.client(), r.up); err == nil {
			t.Fatalf("chunk size %d was accepted", size)
		}
	}
	r.opts.ChunkSize = 1 << 20
	many := make([]source.Entry, platform.MaxFiles+1)
	for i := range many {
		many[i] = source.Entry{Path: fmt.Sprintf("f%05d", i), Size: 1}
	}

	_, err := Push(context.Background(), r.opts, &countingSource{entries: many}, r.client(), r.up)

	if err == nil || !strings.Contains(err.Error(), "at most 10000") || r.gcs.Puts != 0 {
		t.Fatalf("got %v", err)
	}
}
