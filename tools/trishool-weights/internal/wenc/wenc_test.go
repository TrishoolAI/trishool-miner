package wenc

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"testing"
)

type vector struct {
	DataKeyHex      string `json:"data_key_hex"`
	FileSaltHex     string `json:"file_salt_hex"`
	ReleaseID       string `json:"release_id"`
	Path            string `json:"path"`
	ChunkSize       int    `json:"chunk_size"`
	PlaintextHex    string `json:"plaintext_hex"`
	PlaintextSHA256 string `json:"plaintext_sha256"`
	Chunks          int64  `json:"chunks"`
	CiphertextSHA   string `json:"ciphertext_sha256"`
	CiphertextSize  int64  `json:"ciphertext_size"`
}

func mustHex(t *testing.T, s string) []byte {
	t.Helper()
	b, err := hex.DecodeString(s)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// The shared vector was made by the Python encoder: Go must produce the same bytes.
func TestMatchesTheSharedPythonVectorByteForByte(t *testing.T) {
	raw, err := os.ReadFile("../../../../tests/vectors/wenc_v1.json")
	if err != nil {
		t.Fatal(err)
	}
	var v vector
	if err := json.Unmarshal(raw, &v); err != nil {
		t.Fatal(err)
	}
	plain := mustHex(t, v.PlaintextHex)
	var out bytes.Buffer

	sum, err := Encrypt(&out, bytes.NewReader(plain), int64(len(plain)), mustHex(t, v.DataKeyHex), mustHex(t, v.FileSaltHex), v.ReleaseID, v.Path, v.ChunkSize)

	if err != nil {
		t.Fatal(err)
	}
	got := sha256.Sum256(out.Bytes())
	if hex.EncodeToString(got[:]) != v.CiphertextSHA || int64(out.Len()) != v.CiphertextSize {
		t.Fatalf("ciphertext differs from the Python vector")
	}
	if hex.EncodeToString(sum) != v.PlaintextSHA256 || NumChunks(int64(len(plain)), v.ChunkSize) != v.Chunks {
		t.Fatalf("plaintext hash or chunk count differs")
	}
	if EncryptedSize(int64(len(plain)), v.ChunkSize) != v.CiphertextSize {
		t.Fatalf("EncryptedSize differs")
	}
}

func TestAnEmptyFileHasOneEmptyChunk(t *testing.T) {
	var out bytes.Buffer

	_, err := Encrypt(&out, bytes.NewReader(nil), 0, make([]byte, 32), make([]byte, 16), "r", "p", 16)

	if err != nil || out.Len() != HeaderSize+TagSize || EncryptedSize(0, 16) != HeaderSize+TagSize {
		t.Fatalf("empty file: len %d err %v", out.Len(), err)
	}
}

func TestASourceThatChangedSizeIsRefused(t *testing.T) {
	var out bytes.Buffer

	_, longer := Encrypt(&out, bytes.NewReader([]byte("abcdef")), 5, make([]byte, 32), make([]byte, 16), "r", "p", 4)
	_, shorter := Encrypt(&out, bytes.NewReader([]byte("abc")), 5, make([]byte, 32), make([]byte, 16), "r", "p", 4)

	if longer == nil || shorter == nil {
		t.Fatal("a source whose size changed was encrypted")
	}
}
