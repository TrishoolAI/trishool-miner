package keywrap

import (
	"bytes"
	"crypto/ecdh"
	"crypto/rand"
	"testing"
)

func TestAWrappedKeyOpensOnlyForItsReleaseAndKeyStore(t *testing.T) {
	store, _ := ecdh.X25519().GenerateKey(rand.Reader)
	other, _ := ecdh.X25519().GenerateKey(rand.Reader)
	key := bytes.Repeat([]byte{7}, 32)

	w, err := Wrap(key, store.PublicKey().Bytes(), "ks-1", "rel-1")

	if err != nil || w.KID != "ks-1" {
		t.Fatal(err)
	}
	if got, err := Unwrap(w, store, "rel-1"); err != nil || !bytes.Equal(got, key) {
		t.Fatal("does not unwrap")
	}
	if _, err := Unwrap(w, store, "rel-2"); err == nil {
		t.Fatal("opened for another release")
	}
	if _, err := Unwrap(w, other, "rel-1"); err == nil {
		t.Fatal("opened with another key")
	}
}

func TestABadKeyStoreKeyIsRefused(t *testing.T) {
	if _, err := Wrap(make([]byte, 32), []byte("short"), "k", "r"); err == nil {
		t.Fatal("accepted a bad public key")
	}
}
