// Package source lists and streams model files from a local folder or from Hugging Face at a
// pinned commit. Hugging Face LFS files come with their published SHA-256, so a fingerprint
// needs no download for them. An HF token, when given, is sent only to huggingface.co.
package source

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/merkle"
)

type Entry struct {
	Path   string
	Size   int64
	SHA256 string // published hash when the source has one (HF LFS), else ""
}

type Source interface {
	Name() string
	List(ctx context.Context) ([]Entry, error)
	Open(ctx context.Context, path string) (io.ReadCloser, error)
}

var hfRef = regexp.MustCompile(`^([A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*)@([0-9a-f]{40})$`)

// Parse picks the source for --from: an existing folder, or "org/repo@<40-hex commit>".
func Parse(from string, http *http.Client, hfBase, hfToken string) (Source, error) {
	if info, err := os.Stat(from); err == nil && info.IsDir() {
		return &Local{Root: from}, nil
	}
	m := hfRef.FindStringSubmatch(from)
	if m == nil {
		return nil, errors.New("--from: not a folder and not org/repo@<40-hex commit>")
	}
	return &HF{Repo: m[1], Commit: m[2], HTTP: http, Base: strings.TrimRight(hfBase, "/"), Token: hfToken}, nil
}

// ---- local folder ---------------------------------------------------------------------------

type Local struct{ Root string }

func (l *Local) Name() string { return "dir:" + filepath.Base(filepath.Clean(l.Root)) }

func (l *Local) List(ctx context.Context) ([]Entry, error) {
	var out []Entry
	err := filepath.WalkDir(l.Root, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if d.Name() == ".git" {
				return filepath.SkipDir
			}
			return nil
		}
		if !d.Type().IsRegular() {
			return nil // symlinks and devices are not model files
		}
		rel, err := filepath.Rel(l.Root, p)
		if err != nil {
			return err
		}
		rel = filepath.ToSlash(rel)
		if merkle.Excluded[rel] {
			return nil
		}
		info, err := d.Info()
		if err != nil {
			return err
		}
		out = append(out, Entry{Path: rel, Size: info.Size()})
		return nil
	})
	return out, err
}

func (l *Local) Open(ctx context.Context, path string) (io.ReadCloser, error) {
	return os.Open(filepath.Join(l.Root, filepath.FromSlash(path)))
}

// ---- Hugging Face ---------------------------------------------------------------------------

type HF struct {
	Repo, Commit, Base, Token string
	HTTP                      *http.Client
}

func (h *HF) Name() string { return "hf:" + h.Repo + "@" + h.Commit }

type treeItem struct {
	Type string `json:"type"`
	Path string `json:"path"`
	Size int64  `json:"size"`
	LFS  *struct {
		OID  string `json:"oid"`
		Size int64  `json:"size"`
	} `json:"lfs"`
}

func (h *HF) get(ctx context.Context, url string) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	if h.Token != "" {
		req.Header.Set("Authorization", "Bearer "+h.Token)
	}
	return h.HTTP.Do(req)
}

var nextLink = regexp.MustCompile(`<([^>]+)>;\s*rel="next"`)

// List reads the repo tree at the commit (all pages).
func (h *HF) List(ctx context.Context) ([]Entry, error) {
	url := fmt.Sprintf("%s/api/models/%s/tree/%s?recursive=true", h.Base, h.Repo, h.Commit)
	var out []Entry
	for url != "" {
		resp, err := h.get(ctx, url)
		if err != nil {
			return nil, err
		}
		var items []treeItem
		err = json.NewDecoder(resp.Body).Decode(&items)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			return nil, fmt.Errorf("hugging face tree: HTTP %d", resp.StatusCode)
		}
		if err != nil {
			return nil, err
		}
		for _, it := range items {
			if it.Type != "file" || merkle.Excluded[it.Path] {
				continue
			}
			e := Entry{Path: it.Path, Size: it.Size}
			if it.LFS != nil {
				e.SHA256, e.Size = it.LFS.OID, it.LFS.Size
			}
			out = append(out, e)
		}
		url = ""
		if m := nextLink.FindStringSubmatch(resp.Header.Get("Link")); m != nil {
			url = m[1]
		}
	}
	return out, nil
}

func (h *HF) Open(ctx context.Context, path string) (io.ReadCloser, error) {
	resp, err := h.get(ctx, fmt.Sprintf("%s/%s/resolve/%s/%s", h.Base, h.Repo, h.Commit, path))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		resp.Body.Close()
		return nil, fmt.Errorf("hugging face %s: HTTP %d", path, resp.StatusCode)
	}
	return resp.Body, nil
}
