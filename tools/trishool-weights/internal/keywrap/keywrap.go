// Package keywrap wraps a release's data key to the platform key store's X25519 public key, so
// it never leaves the admin's machine in clear: the same construction as the box's weights_key
// (X25519 + HKDF-SHA256 + AES-256-GCM) with its own label "trishool-keystore-v1|".
package keywrap

import (
	"crypto/aes"
	"crypto/cipher"
	"crypto/ecdh"
	"crypto/hkdf"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"errors"
)

const Label = "trishool-keystore-v1|"

type Wrapped struct {
	KID   string `json:"kid"`
	EPK   string `json:"epk"`
	Nonce string `json:"nonce"`
	CT    string `json:"ct"`
}

var b64 = base64.RawURLEncoding

// Wrap encrypts secret to the key store public key (32 raw bytes) for one release.
func Wrap(secret, keystorePub []byte, kid, releaseID string) (Wrapped, error) {
	pub, err := ecdh.X25519().NewPublicKey(keystorePub)
	if err != nil {
		return Wrapped{}, errors.New("keywrap: bad key store public key")
	}
	eph, err := ecdh.X25519().GenerateKey(rand.Reader)
	if err != nil {
		return Wrapped{}, err
	}
	shared, err := eph.ECDH(pub)
	if err != nil {
		return Wrapped{}, err
	}
	epk := eph.PublicKey().Bytes()
	kek, err := hkdf.Key(sha256.New, shared, append(append([]byte{}, epk...), keystorePub...), Label+releaseID, 32)
	if err != nil {
		return Wrapped{}, err
	}
	block, err := aes.NewCipher(kek)
	if err != nil {
		return Wrapped{}, err
	}
	gcm, err := cipher.NewGCM(block)
	if err != nil {
		return Wrapped{}, err
	}
	nonce := make([]byte, 12)
	if _, err := rand.Read(nonce); err != nil {
		return Wrapped{}, err
	}
	ct := gcm.Seal(nil, nonce, secret, []byte(releaseID))
	return Wrapped{KID: kid, EPK: b64.EncodeToString(epk), Nonce: b64.EncodeToString(nonce), CT: b64.EncodeToString(ct)}, nil
}

// Unwrap is the key store's side; here for tests and the cross-check with Python.
func Unwrap(w Wrapped, priv *ecdh.PrivateKey, releaseID string) ([]byte, error) {
	epk, err1 := b64.DecodeString(w.EPK)
	nonce, err2 := b64.DecodeString(w.Nonce)
	ct, err3 := b64.DecodeString(w.CT)
	if err1 != nil || err2 != nil || err3 != nil {
		return nil, errors.New("keywrap: bad encoding")
	}
	peer, err := ecdh.X25519().NewPublicKey(epk)
	if err != nil {
		return nil, err
	}
	shared, err := priv.ECDH(peer)
	if err != nil {
		return nil, err
	}
	kek, err := hkdf.Key(sha256.New, shared, append(append([]byte{}, epk...), priv.PublicKey().Bytes()...), Label+releaseID, 32)
	if err != nil {
		return nil, err
	}
	block, err := aes.NewCipher(kek)
	if err != nil {
		return nil, err
	}
	gcm, err := cipher.NewGCM(block)
	if err != nil {
		return nil, err
	}
	return gcm.Open(nil, nonce, ct, []byte(releaseID))
}
