// Package push runs `push` and `fingerprint`. push: list the source, get a release id and signed
// upload URLs from the platform, stream every file through SHA-256 + wenc v1 (one fresh data key
// for the release) into its GCS resumable upload, a few files at a time, then wrap the data key
// to the key store and register manifest + root + wrapped key. A run that stops resumes from a
// state file (mode 0600, removed after registration): it holds the data key, because resumed
// files must use the same key. Nothing here prints a key, a link or a token.
package push

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sync"

	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/gcs"
	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/guard"
	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/keywrap"
	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/merkle"
	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/platform"
	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/progress"
	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/source"
	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/wenc"
)

type Options struct {
	ModelID   string
	ChunkSize int
	Parallel  int
	StateDir  string
	Progress  *progress.Reporter
}

type Result struct {
	ReleaseID        string `json:"release_id"`
	MerkleRoot       string `json:"merkle_root"`
	Files            int    `json:"files"`
	Bytes            int64  `json:"bytes"`
	FingerprintState string `json:"fingerprint_state"`
}

type fileState struct {
	SaltHex string `json:"salt_hex"`
	Session string `json:"session,omitempty"`
	SHA256  string `json:"sha256,omitempty"`
	Done    bool   `json:"done"`
}

type state struct {
	Model      string                `json:"model"`
	Source     string                `json:"source"`
	ChunkSize  int                   `json:"chunk_size"`
	ReleaseID  string                `json:"release_id"`
	DataKeyHex string                `json:"data_key_hex"`
	Files      map[string]*fileState `json:"files"`
	path       string
	mu         sync.Mutex
}

func statePath(dir, model, src string, chunk int) string {
	id := sha256.Sum256([]byte(fmt.Sprintf("%s|%s|%d", model, src, chunk)))
	return filepath.Join(dir, hex.EncodeToString(id[:8])+".json")
}

func (s *state) save() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	raw, err := json.Marshal(s)
	if err != nil {
		return err
	}
	tmp := s.path + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, s.path)
}

func loadState(path string) (*state, error) {
	raw, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var s state
	if err := json.Unmarshal(raw, &s); err != nil {
		return nil, fmt.Errorf("state file %s is unreadable; remove it to start over", path)
	}
	s.path = path
	return &s, nil
}

func randomBytes(n int) []byte {
	b := make([]byte, n)
	if _, err := rand.Read(b); err != nil {
		panic(err) // the OS random source failing is not recoverable
	}
	return b
}

func list(ctx context.Context, src source.Source) ([]source.Entry, error) {
	entries, err := src.List(ctx)
	if err != nil {
		return nil, err
	}
	files := make([]merkle.File, len(entries))
	for i, e := range entries {
		files[i] = merkle.File{Path: e.Path, Size: e.Size, SHA256: "0000000000000000000000000000000000000000000000000000000000000000"}
	}
	merkle.Sort(files)
	byPath := map[string]source.Entry{}
	for _, e := range entries {
		byPath[e.Path] = e
	}
	sorted := make([]source.Entry, len(files))
	for i, f := range files {
		sorted[i] = byPath[f.Path]
	}
	if err := merkle.Validate(files); err != nil {
		return nil, err
	}
	return sorted, nil
}

// Push uploads the release and registers it. See the package comment.
func Push(ctx context.Context, o Options, src source.Source, plat *platform.Client, up *gcs.Uploader) (Result, error) {
	if o.ChunkSize < platform.MinChunkSize || o.ChunkSize > platform.MaxChunkSize {
		return Result{}, errors.New("chunk size must be 1 MiB to 1 GiB")
	}
	entries, err := list(ctx, src)
	if err != nil {
		return Result{}, err
	}
	if len(entries) > platform.MaxFiles {
		return Result{}, fmt.Errorf("%d files: the platform takes at most %d per release", len(entries), platform.MaxFiles)
	}
	ks, err := plat.KeystoreKey(ctx)
	if err != nil {
		return Result{}, err
	}
	ksPub, err := base64.RawURLEncoding.DecodeString(ks.PublicKey)
	if err != nil || len(ksPub) != 32 {
		return Result{}, errors.New("platform: bad key store public key")
	}
	if err := os.MkdirAll(o.StateDir, 0o700); err != nil {
		return Result{}, err
	}
	st, err := loadState(statePath(o.StateDir, o.ModelID, src.Name(), o.ChunkSize))
	if err != nil {
		return Result{}, err
	}
	urls := map[string]string{}
	if st == nil {
		st = &state{Model: o.ModelID, Source: src.Name(), ChunkSize: o.ChunkSize, Files: map[string]*fileState{},
			DataKeyHex: hex.EncodeToString(randomBytes(32)), path: statePath(o.StateDir, o.ModelID, src.Name(), o.ChunkSize)}
		files := make([]platform.UploadFile, len(entries))
		for i, e := range entries {
			files[i] = platform.UploadFile{Path: e.Path, Size: e.Size, EncryptedSize: wenc.EncryptedSize(e.Size, o.ChunkSize)}
			st.Files[e.Path] = &fileState{SaltHex: hex.EncodeToString(randomBytes(16))}
		}
		ups, err := plat.CreateUploads(ctx, o.ModelID, o.ChunkSize, files)
		if err != nil {
			return Result{}, err
		}
		st.ReleaseID = ups.ReleaseID
		for _, u := range ups.Uploads {
			urls[u.Path] = u.URL
		}
		if err := st.save(); err != nil {
			return Result{}, err
		}
	}
	dataKey, _ := hex.DecodeString(st.DataKeyHex)
	defer clear(dataKey)

	p := o.Progress
	var totalBytes int64
	for _, e := range entries {
		totalBytes += wenc.EncryptedSize(e.Size, o.ChunkSize)
	}
	p.SetTotals(totalBytes, int64(len(entries)))

	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	var renewMu sync.Mutex
	renew := func(path string) (string, error) {
		renewMu.Lock()
		defer renewMu.Unlock()
		ups, err := plat.RenewUploads(ctx, st.ReleaseID, []string{path})
		if err != nil {
			return "", err
		}
		for _, u := range ups.Uploads {
			if u.Path == path {
				return u.URL, nil
			}
		}
		return "", fmt.Errorf("platform gave no upload link for %s", path)
	}

	work := make(chan source.Entry)
	var wg sync.WaitGroup
	for w := 0; w < max(1, o.Parallel); w++ {
		wg.Add(1)
		guard.Go(func() error {
			defer wg.Done()
			for e := range work {
				if err := pushFile(ctx, e, st, dataKey, urls[e.Path], renew, src, up, p); err != nil {
					return fmt.Errorf("%s: %w", e.Path, err)
				}
			}
			return nil
		}, func(err error) { cancel(err) })
	}
	for _, e := range entries {
		if st.Files[e.Path].Done {
			p.Add(wenc.EncryptedSize(e.Size, o.ChunkSize))
			p.FileDone()
			continue
		}
		select {
		case work <- e:
		case <-ctx.Done():
		}
	}
	close(work)
	wg.Wait()
	if err := context.Cause(ctx); err != nil {
		return Result{}, err
	}

	reg := platform.Registration{}
	reg.Manifest.ChunkSize = o.ChunkSize
	leaves := make([]merkle.File, len(entries))
	var total int64
	for i, e := range entries {
		fs := st.Files[e.Path]
		reg.Manifest.Files = append(reg.Manifest.Files, platform.ManifestFile{Path: e.Path, Size: e.Size, SHA256: fs.SHA256, Chunks: wenc.NumChunks(e.Size, o.ChunkSize)})
		leaves[i] = merkle.File{Path: e.Path, Size: e.Size, SHA256: fs.SHA256}
		total += e.Size
	}
	root, err := merkle.Root(leaves)
	if err != nil {
		return Result{}, err
	}
	reg.MerkleRoot = root
	reg.WrappedKey, err = keywrap.Wrap(dataKey, ksPub, ks.KID, st.ReleaseID)
	if err != nil {
		return Result{}, err
	}
	out, err := plat.Register(ctx, st.ReleaseID, reg)
	var refused *platform.Error
	if errors.As(err, &refused) && refused.Code == "upload_registered" {
		// An earlier run registered this release and stopped before removing its state.
		out, err = platform.Registered{ReleaseID: st.ReleaseID, FingerprintState: "already_registered"}, nil
	}
	if err != nil {
		return Result{}, err
	}
	if err := os.Remove(st.path); err != nil {
		return Result{}, fmt.Errorf("registered, but the state file (holds the data key) was not removed: %w", err)
	}
	return Result{ReleaseID: st.ReleaseID, MerkleRoot: root, Files: len(entries), Bytes: total, FingerprintState: out.FingerprintState}, nil
}

func pushFile(ctx context.Context, e source.Entry, st *state, dataKey []byte, url string,
	renew func(string) (string, error), src source.Source, up *gcs.Uploader, p *progress.Reporter) error {
	st.mu.Lock()
	fs := st.Files[e.Path]
	st.mu.Unlock()
	salt, _ := hex.DecodeString(fs.SaltHex)
	encSize := wenc.EncryptedSize(e.Size, st.ChunkSize)
	for attempt := 0; attempt < 2; attempt++ {
		if fs.Session == "" {
			if url == "" {
				var err error
				if url, err = renew(e.Path); err != nil {
					return err
				}
			}
			session, err := up.Start(ctx, url)
			if errors.Is(err, gcs.ErrRefused) && attempt == 0 {
				url = "" // expired link: ask for a new one
				continue
			}
			if err != nil {
				return err
			}
			st.mu.Lock()
			fs.Session = session
			st.mu.Unlock()
			if err := st.save(); err != nil {
				return err
			}
		}
		sum, err := streamFile(ctx, e, st, dataKey, salt, fs.Session, encSize, src, up, p)
		if errors.Is(err, gcs.ErrRefused) && attempt == 0 {
			st.mu.Lock()
			fs.Session = "" // the session is gone: start this file again on a new link
			st.mu.Unlock()
			url = ""
			continue
		}
		if err != nil {
			return err
		}
		if e.SHA256 != "" && e.SHA256 != sum {
			return errors.New("the bytes read differ from the source's published SHA-256")
		}
		st.mu.Lock()
		fs.SHA256, fs.Done = sum, true
		st.mu.Unlock()
		p.FileDone()
		return st.save()
	}
	return errors.New("upload link refused twice")
}

func streamFile(ctx context.Context, e source.Entry, st *state, dataKey, salt []byte, session string,
	encSize int64, src source.Source, up *gcs.Uploader, p *progress.Reporter) (string, error) {
	rc, err := src.Open(ctx, e.Path)
	if err != nil {
		return "", err
	}
	defer rc.Close()
	pr, pw := io.Pipe()
	sums := make(chan []byte, 1)
	guard.Go(func() error {
		sum, err := wenc.Encrypt(pw, rc, e.Size, dataKey, salt, st.ReleaseID, e.Path, st.ChunkSize)
		sums <- sum
		return pw.CloseWithError(err)
	}, func(err error) {
		select {
		case sums <- nil: // a panic: no sum, and the upload side sees the pipe fail
		default:
		}
		_ = pw.CloseWithError(err) // always nil for a pipe
	})
	err = up.Upload(ctx, session, pr, encSize, p.Add)
	_ = pr.CloseWithError(errors.New("upload stopped")) // always nil for a pipe
	sum := <-sums
	if err != nil {
		return "", err
	}
	if sum == nil {
		return "", errors.New("encryption failed")
	}
	return hex.EncodeToString(sum), nil
}

// Fingerprint builds the manifest and root: published hashes where the source has them (no
// download), the real bytes otherwise.
func Fingerprint(ctx context.Context, src source.Source, parallel int, p *progress.Reporter) ([]merkle.File, string, error) {
	entries, err := list(ctx, src)
	if err != nil {
		return nil, "", err
	}
	files := make([]merkle.File, len(entries))
	var toRead int64
	for _, e := range entries {
		if e.SHA256 == "" {
			toRead += e.Size
		}
	}
	p.SetTotals(toRead, int64(len(entries)))
	var wg sync.WaitGroup
	errs := make(chan error, len(entries))
	limit := make(chan struct{}, max(1, parallel))
	for i, e := range entries {
		files[i] = merkle.File{Path: e.Path, Size: e.Size, SHA256: e.SHA256}
		if e.SHA256 != "" {
			p.FileDone()
			continue
		}
		wg.Add(1)
		guard.Go(func() error {
			defer wg.Done()
			limit <- struct{}{}
			defer func() { <-limit }()
			rc, err := src.Open(ctx, e.Path)
			if err != nil {
				return err
			}
			defer rc.Close() //nolint:errcheck // read path
			h := sha256.New()
			n, err := io.Copy(h, io.TeeReader(rc, counter{p}))
			if err != nil || n != e.Size {
				return fmt.Errorf("%s: read %d of %d bytes", e.Path, n, e.Size)
			}
			files[i].SHA256 = hex.EncodeToString(h.Sum(nil))
			p.FileDone()
			return nil
		}, func(err error) { errs <- err })
	}
	wg.Wait()
	close(errs)
	if err := <-errs; err != nil {
		return nil, "", err
	}
	root, err := merkle.Root(files)
	return files, root, err
}

type counter struct{ p *progress.Reporter }

func (c counter) Write(b []byte) (int, error) { c.p.Add(int64(len(b))); return len(b), nil }
