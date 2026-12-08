// Package gcstest is a fake GCS resumable-upload server for the push tool's tests: whole
// 256 KiB units per chunk, optional partial commits answered 503, and refusals.
package gcstest

import (
	"bytes"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"

	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/gcs"
)

// FakeGCS speaks the resumable upload protocol: commits whole 256 KiB units of each chunk
// except the final one, can drop a request after taking part of it, and can refuse.
type Fake struct {
	mu        sync.Mutex
	Objects   map[string][]byte
	Refuse    bool
	DropEvery int // every n-th PUT with data fails after committing half of it
	Puts      int
	Srv       *httptest.Server
}

func New() *Fake {
	f := &Fake{Objects: map[string][]byte{}}
	f.Srv = httptest.NewServer(http.HandlerFunc(f.handle))
	return f
}

func (f *Fake) handle(w http.ResponseWriter, r *http.Request) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.Refuse || strings.HasPrefix(r.URL.Path, "/expired/") {
		w.WriteHeader(403)
		return
	}
	switch {
	case r.Method == http.MethodPost && r.Header.Get("x-goog-resumable") == "start":
		name := strings.TrimPrefix(r.URL.Path, "/start/")
		f.Objects["pending:"+name] = []byte{}
		w.Header().Set("Location", f.Srv.URL+"/session/"+name)
		w.WriteHeader(201)
	case r.Method == http.MethodPut && strings.HasPrefix(r.URL.Path, "/session/"):
		name := strings.TrimPrefix(r.URL.Path, "/session/")
		have, ok := f.Objects["pending:"+name]
		if !ok {
			if _, done := f.Objects[name]; done {
				w.WriteHeader(200)
				return
			}
			w.WriteHeader(404)
			return
		}
		cr := r.Header.Get("Content-Range")
		body := new(bytes.Buffer)
		if _, err := body.ReadFrom(r.Body); err != nil {
			w.WriteHeader(400)
			return
		}
		var total int64
		if strings.HasPrefix(cr, "bytes */") {
			total, _ = strconv.ParseInt(strings.TrimPrefix(cr, "bytes */"), 10, 64)
		} else {
			var a, b int64
			n, err := fmt.Sscanf(cr, "bytes %d-%d/%d", &a, &b, &total)
			if err != nil || n != 3 || a != int64(len(have)) {
				w.WriteHeader(400)
				return
			}
			data := body.Bytes()
			f.Puts++
			final := a+int64(len(data)) == total
			take := len(data)
			if !final {
				take -= take % gcs.Quantum
			}
			if f.DropEvery > 0 && f.Puts%f.DropEvery == 0 {
				take = (take / 2) - (take/2)%gcs.Quantum
				have = append(have, data[:take]...)
				f.Objects["pending:"+name] = have
				// Hijack-free "drop": answer 503 after committing part.
				w.WriteHeader(503)
				return
			}
			have = append(have, data[:take]...)
			f.Objects["pending:"+name] = have
		}
		if int64(len(have)) == total {
			f.Objects[name] = have
			delete(f.Objects, "pending:"+name)
			w.WriteHeader(201)
			return
		}
		if len(have) > 0 {
			w.Header().Set("Range", fmt.Sprintf("bytes=0-%d", len(have)-1))
		}
		w.WriteHeader(308)
	default:
		w.WriteHeader(400)
	}
}
