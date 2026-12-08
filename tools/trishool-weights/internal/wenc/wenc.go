// Package wenc writes wenc v1, the box's encrypted weights format (agent/weights/FORMAT.md in
// this repo). It must stay byte-identical to the Python encoder: the shared vector
// tests/vectors/wenc_v1.json and the cross-test in tests/unit/agent/weights check it.
package wenc

import (
	"crypto/aes"
	"crypto/cipher"
	"crypto/hkdf"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"io"
)

const (
	HeaderSize       = 64
	TagSize          = 16
	Version          = 1
	DefaultChunkSize = 64 * 1024 * 1024
)

var (
	magic = []byte("TWENC1\x00\x00")
	label = []byte("trishool-wenc-v1")
)

// NumChunks is max(1, ceil(size/chunkSize)): an empty file has one empty chunk.
func NumChunks(size int64, chunkSize int) int64 {
	n := (size + int64(chunkSize) - 1) / int64(chunkSize)
	if n < 1 {
		return 1
	}
	return n
}

// EncryptedSize is the size of the .wenc object for a plaintext of `size` bytes.
func EncryptedSize(size int64, chunkSize int) int64 {
	return HeaderSize + size + NumChunks(size, chunkSize)*TagSize
}

func Header(chunkSize int, size int64, salt []byte) []byte {
	h := make([]byte, HeaderSize)
	copy(h, magic)
	binary.BigEndian.PutUint32(h[8:], Version)
	binary.BigEndian.PutUint32(h[12:], uint32(chunkSize))
	binary.BigEndian.PutUint64(h[16:], uint64(size))
	copy(h[24:40], salt)
	return h
}

// FileKey = HKDF-SHA256(data_key, salt=file_salt, info="trishool-wenc-v1|" + release + "|" + path).
func FileKey(dataKey, salt []byte, releaseID, path string) ([]byte, error) {
	info := string(label) + "|" + releaseID + "|" + path
	return hkdf.Key(sha256.New, dataKey, salt, info, 32)
}

func lp(b []byte) []byte {
	out := make([]byte, 4+len(b))
	binary.BigEndian.PutUint32(out, uint32(len(b)))
	copy(out[4:], b)
	return out
}

func chunkAAD(releaseID, path string, index uint32, last bool) []byte {
	aad := append([]byte{}, label...)
	aad = append(aad, lp([]byte(releaseID))...)
	aad = append(aad, lp([]byte(path))...)
	tail := make([]byte, 5)
	binary.BigEndian.PutUint32(tail, index)
	if last {
		tail[4] = 1
	}
	return append(aad, tail...)
}

func chunkNonce(index uint32) []byte {
	n := make([]byte, 12)
	binary.BigEndian.PutUint32(n[8:], index)
	return n
}

// Encrypt streams `size` plaintext bytes from src to dst as one wenc v1 object and returns the
// plaintext SHA-256. dataKey is 32 bytes, salt 16 random bytes (fresh per file).
func Encrypt(dst io.Writer, src io.Reader, size int64, dataKey, salt []byte, releaseID, path string, chunkSize int) ([]byte, error) {
	if len(dataKey) != 32 || len(salt) != 16 || chunkSize <= 0 {
		return nil, errors.New("wenc: bad key, salt or chunk size")
	}
	key, err := FileKey(dataKey, salt, releaseID, path)
	if err != nil {
		return nil, err
	}
	block, err := aes.NewCipher(key)
	if err != nil {
		return nil, err
	}
	gcm, err := cipher.NewGCM(block)
	if err != nil {
		return nil, err
	}
	if _, err := dst.Write(Header(chunkSize, size, salt)); err != nil {
		return nil, err
	}
	sum := sha256.New()
	n := NumChunks(size, chunkSize)
	plain := make([]byte, chunkSize)
	sealed := make([]byte, 0, chunkSize+TagSize)
	left := size
	for i := int64(0); i < n; i++ {
		want := int64(chunkSize)
		if left < want {
			want = left
		}
		if _, err := io.ReadFull(src, plain[:want]); err != nil {
			return nil, err
		}
		left -= want
		sum.Write(plain[:want])
		last := i == n-1
		sealed = gcm.Seal(sealed[:0], chunkNonce(uint32(i)), plain[:want], chunkAAD(releaseID, path, uint32(i), last))
		if _, err := dst.Write(sealed); err != nil {
			return nil, err
		}
	}
	// A source longer than its declared size is a changed file: refuse it.
	var probe [1]byte
	if k, _ := src.Read(probe[:]); k != 0 {
		return nil, errors.New("wenc: source longer than its size")
	}
	return sum.Sum(nil), nil
}

// Decrypt opens a whole wenc v1 object (tests and checks; the box has its own streaming reader).
func Decrypt(blob, dataKey []byte, releaseID, path string) ([]byte, error) {
	if len(blob) < HeaderSize || string(blob[:8]) != string(magic) {
		return nil, errors.New("wenc: bad header")
	}
	chunkSize := int(binary.BigEndian.Uint32(blob[12:]))
	size := int64(binary.BigEndian.Uint64(blob[16:]))
	key, err := FileKey(dataKey, blob[24:40], releaseID, path)
	if err != nil {
		return nil, err
	}
	block, err := aes.NewCipher(key)
	if err != nil {
		return nil, err
	}
	gcm, err := cipher.NewGCM(block)
	if err != nil {
		return nil, err
	}
	n := NumChunks(size, chunkSize)
	if int64(len(blob)) != EncryptedSize(size, chunkSize) {
		return nil, errors.New("wenc: wrong length")
	}
	out := make([]byte, 0, size)
	pos := int64(HeaderSize)
	for i := int64(0); i < n; i++ {
		plain := int64(chunkSize)
		if i == n-1 {
			plain = size - i*int64(chunkSize)
		}
		wire := blob[pos : pos+plain+TagSize]
		opened, err := gcm.Open(nil, chunkNonce(uint32(i)), wire, chunkAAD(releaseID, path, uint32(i), i == n-1))
		if err != nil {
			return nil, errors.New("wenc: chunk does not open")
		}
		out = append(out, opened...)
		pos += plain + TagSize
	}
	return out, nil
}
