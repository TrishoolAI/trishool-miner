package gcs_test

import (
	"bytes"
	"context"
	"crypto/rand"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/gcs"
	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/gcs/gcstest"
)

func uploader(srv *httptest.Server) *gcs.Uploader {
	return &gcs.Uploader{HTTP: srv.Client(), ChunkBytes: 2 * gcs.Quantum, Retries: 5, Backoff: time.Millisecond, Sleep: func(time.Duration) {}}
}

func randomBytes(n int) []byte {
	b := make([]byte, n)
	rand.Read(b)
	return b
}

func TestAnObjectArrivesWholeThroughDropsAndRetries(t *testing.T) {
	f := gcstest.New()
	defer f.Srv.Close()
	f.DropEvery = 3
	data := randomBytes(5*gcs.Quantum + 123)
	u := uploader(f.Srv)
	var sent int64

	session, err := u.Start(context.Background(), f.Srv.URL+"/start/a")
	if err != nil {
		t.Fatal(err)
	}
	err = u.Upload(context.Background(), session, bytes.NewReader(data), int64(len(data)), func(n int64) { sent += n })

	if err != nil || !bytes.Equal(f.Objects["a"], data) || sent != int64(len(data)) {
		t.Fatalf("err %v, got %d bytes, sent %d", err, len(f.Objects["a"]), sent)
	}
}

func TestAResumedSessionSendsOnlyTheRest(t *testing.T) {
	f := gcstest.New()
	defer f.Srv.Close()
	data := randomBytes(4*gcs.Quantum + 9)
	u := uploader(f.Srv)
	session, _ := u.Start(context.Background(), f.Srv.URL+"/start/b")
	f.Objects["pending:b"] = append([]byte{}, data[:2*gcs.Quantum]...) // an earlier run sent this
	putsBefore := f.Puts

	err := u.Upload(context.Background(), session, bytes.NewReader(data), int64(len(data)), func(int64) {})

	if err != nil || !bytes.Equal(f.Objects["b"], data) || f.Puts-putsBefore != 2 {
		t.Fatalf("err %v, puts %d", err, f.Puts-putsBefore)
	}
}

func TestARefusedLinkIsNamed(t *testing.T) {
	f := gcstest.New()
	defer f.Srv.Close()
	f.Refuse = true

	_, err := uploader(f.Srv).Start(context.Background(), f.Srv.URL+"/start/c?X-Goog-Signature=secret")

	if !errors.Is(err, gcs.ErrRefused) || strings.Contains(err.Error(), "secret") {
		t.Fatalf("got %v", err)
	}
}

func TestANetworkErrorNeverCarriesTheURL(t *testing.T) {
	u := &gcs.Uploader{HTTP: http.DefaultClient, ChunkBytes: gcs.Quantum}

	_, err := u.Start(context.Background(), "http://127.0.0.1:1/start/x?X-Goog-Signature=secret")

	if err == nil || strings.Contains(err.Error(), "secret") || strings.Contains(err.Error(), "127.0.0.1:1/start") {
		t.Fatalf("got %v", err)
	}
}
