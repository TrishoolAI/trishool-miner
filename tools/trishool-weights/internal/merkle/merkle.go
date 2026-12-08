// Package merkle is weights manifest v1: per-file SHA-256 entries sorted by path and their
// Merkle root. Byte-identical to the box and the platform (tests/vectors/weights_manifest_v1.json).
package merkle

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"regexp"
	"sort"
	"strings"
)

var (
	leafPrefix = []byte("trishool-weights-v1\x00")
	hex64      = regexp.MustCompile(`^[0-9a-f]{64}$`)
)

// Excluded never appears in a manifest (vectors `excluded_paths`).
var Excluded = map[string]bool{".gitattributes": true}

type File struct {
	Path   string `json:"path"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256"`
}

func Leaf(path, sha256Hex string) ([]byte, error) {
	digest, err := hex.DecodeString(sha256Hex)
	if err != nil || len(digest) != 32 {
		return nil, errors.New("merkle: bad sha256")
	}
	h := sha256.New()
	h.Write(leafPrefix)
	h.Write([]byte(path))
	h.Write([]byte{0})
	h.Write(digest)
	return h.Sum(nil), nil
}

// Root over files already sorted by path; an odd node is promoted unchanged.
func Root(files []File) (string, error) {
	if len(files) == 0 {
		return "", errors.New("merkle: no files")
	}
	level := make([][]byte, len(files))
	for i, f := range files {
		leaf, err := Leaf(f.Path, f.SHA256)
		if err != nil {
			return "", err
		}
		level[i] = leaf
	}
	for len(level) > 1 {
		next := make([][]byte, 0, (len(level)+1)/2)
		for i := 0; i+1 < len(level); i += 2 {
			pair := sha256.Sum256(append(append([]byte{}, level[i]...), level[i+1]...))
			next = append(next, pair[:])
		}
		if len(level)%2 == 1 {
			next = append(next, level[len(level)-1])
		}
		level = next
	}
	return hex.EncodeToString(level[0]), nil
}

// Sort orders files bytewise by path, as the manifest requires.
func Sort(files []File) {
	sort.Slice(files, func(i, j int) bool { return bytes.Compare([]byte(files[i].Path), []byte(files[j].Path)) < 0 })
}

func SafePath(p string) bool {
	if p == "" || strings.HasPrefix(p, "/") || strings.ContainsAny(p, "\\\x00") {
		return false
	}
	for _, part := range strings.Split(p, "/") {
		if part == "" || part == "." || part == ".." {
			return false
		}
	}
	return true
}

// Validate refuses what the box refuses: empty, unsorted, duplicate, unsafe or excluded paths,
// negative sizes, hashes that are not 64 lowercase hex.
func Validate(files []File) error {
	if len(files) == 0 {
		return errors.New("manifest: no files")
	}
	for i, f := range files {
		if !SafePath(f.Path) || Excluded[f.Path] || f.Size < 0 || !hex64.MatchString(f.SHA256) {
			return errors.New("manifest: bad entry " + f.Path)
		}
		if i > 0 && bytes.Compare([]byte(files[i-1].Path), []byte(f.Path)) >= 0 {
			return errors.New("manifest: not sorted or duplicate at " + f.Path)
		}
	}
	return nil
}

// Parse reads a manifest strictly (an unknown field is refused, as the box does) and validates it.
func Parse(raw []byte) ([]File, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	var files []File
	if err := dec.Decode(&files); err != nil {
		return nil, errors.New("manifest: " + err.Error())
	}
	return files, Validate(files)
}
