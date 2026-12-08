// Package platform calls the admin endpoints the push tool needs (CONTRACT §10): the key
// store's public key, signed upload URLs, release registration and fingerprints. The admin key
// goes only in the Authorization header and never into an error.
package platform

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/keywrap"
	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/merkle"
)

// Error is a refusal from the platform: its HTTP status and machine code (e.g. objects_missing).
type Error struct {
	Method, Path, Code string
	Status             int
}

func (e *Error) Error() string {
	return fmt.Sprintf("platform %s %s: HTTP %d %s", e.Method, e.Path, e.Status, e.Code)
}

// Limits the platform's upload endpoint enforces; the tool checks them before reading a byte.
const (
	MinChunkSize = 1 << 20
	MaxChunkSize = 1 << 30
	MaxFiles     = 10_000
)

type Client struct {
	Base string
	Key  string
	HTTP *http.Client
}

type KeystoreKey struct {
	KID       string `json:"kid"`
	PublicKey string `json:"public_key"` // b64url X25519
}

type UploadFile struct {
	Path          string `json:"path"`
	Size          int64  `json:"size"`
	EncryptedSize int64  `json:"encrypted_size"`
}

type Upload struct {
	Path string `json:"path"`
	URL  string `json:"url"`
}

type Uploads struct {
	ReleaseID string   `json:"release_id"`
	ExpiresAt int64    `json:"expires_at"`
	Uploads   []Upload `json:"uploads"`
}

type ManifestFile struct {
	Path   string `json:"path"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256"`
	Chunks int64  `json:"chunks"`
}

type Registration struct {
	Manifest struct {
		ChunkSize int            `json:"chunk_size"`
		Files     []ManifestFile `json:"files"`
	} `json:"manifest"`
	MerkleRoot string          `json:"merkle_root"`
	WrappedKey keywrap.Wrapped `json:"wrapped_key"`
}

type Registered struct {
	ReleaseID        string `json:"release_id"`
	FingerprintState string `json:"fingerprint_state"`
}

type Fingerprint struct {
	ModelID    string        `json:"model_id"`
	Source     string        `json:"source"`
	Manifest   []merkle.File `json:"manifest"`
	MerkleRoot string        `json:"merkle_root"`
}

func (c *Client) call(ctx context.Context, method, path string, in, out any) error {
	var body io.Reader
	if in != nil {
		raw, err := json.Marshal(in)
		if err != nil {
			return err
		}
		body = bytes.NewReader(raw)
	}
	req, err := http.NewRequestWithContext(ctx, method, strings.TrimRight(c.Base, "/")+path, body)
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+c.Key)
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return fmt.Errorf("platform %s %s: network error", method, path)
	}
	defer resp.Body.Close()
	if resp.StatusCode/100 != 2 {
		var e struct {
			Error struct {
				Code string `json:"code"`
			} `json:"error"`
		}
		_ = json.NewDecoder(io.LimitReader(resp.Body, 64*1024)).Decode(&e)
		return &Error{Method: method, Path: path, Code: e.Error.Code, Status: resp.StatusCode}
	}
	if out == nil {
		return nil
	}
	return json.NewDecoder(resp.Body).Decode(out)
}

func (c *Client) KeystoreKey(ctx context.Context) (KeystoreKey, error) {
	var k KeystoreKey
	return k, c.call(ctx, http.MethodGet, "/admin/v1/weights/keystore-key", nil, &k)
}

func (c *Client) CreateUploads(ctx context.Context, modelID string, chunkSize int, files []UploadFile) (Uploads, error) {
	var u Uploads
	in := map[string]any{"model_id": modelID, "chunk_size": chunkSize, "files": files}
	return u, c.call(ctx, http.MethodPost, "/admin/v1/weights/uploads", in, &u)
}

func (c *Client) RenewUploads(ctx context.Context, releaseID string, paths []string) (Uploads, error) {
	var u Uploads
	in := map[string]any{"paths": paths}
	return u, c.call(ctx, http.MethodPost, "/admin/v1/weights/uploads/"+releaseID+"/urls", in, &u)
}

func (c *Client) Register(ctx context.Context, releaseID string, r Registration) (Registered, error) {
	var out Registered
	return out, c.call(ctx, http.MethodPost, "/admin/v1/weights/releases/"+releaseID+"/register", r, &out)
}

func (c *Client) Fingerprint(ctx context.Context, f Fingerprint) error {
	return c.call(ctx, http.MethodPost, "/admin/v1/weights/fingerprints", f, nil)
}
