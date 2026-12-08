package merkle

import (
	"encoding/hex"
	"encoding/json"
	"os"
	"testing"
)

type vectors struct {
	LeafPrefixHex string   `json:"leaf_prefix_hex"`
	ExcludedPaths []string `json:"excluded_paths"`
	Cases         []struct {
		Name       string   `json:"name"`
		Manifest   []File   `json:"manifest"`
		Leaves     []string `json:"leaves"`
		MerkleRoot string   `json:"merkle_root"`
	} `json:"cases"`
	Tamper struct {
		Manifest           []File `json:"manifest"`
		MerkleRoot         string `json:"merkle_root"`
		TamperedManifest   []File `json:"tampered_manifest"`
		TamperedMerkleRoot string `json:"tampered_merkle_root"`
	} `json:"tamper"`
	Invalid []struct {
		Name     string          `json:"name"`
		Manifest json.RawMessage `json:"manifest"`
	} `json:"invalid"`
}

func load(t *testing.T) vectors {
	t.Helper()
	raw, err := os.ReadFile("../../../../tests/vectors/weights_manifest_v1.json")
	if err != nil {
		t.Fatal(err)
	}
	var v vectors
	if err := json.Unmarshal(raw, &v); err != nil {
		t.Fatal(err)
	}
	return v
}

func TestSharedVectorsGiveTheSameLeavesAndRoot(t *testing.T) {
	v := load(t)
	if hex.EncodeToString(leafPrefix) != v.LeafPrefixHex {
		t.Fatal("leaf prefix differs")
	}
	for _, c := range v.Cases {
		for i, f := range c.Manifest {
			leaf, _ := Leaf(f.Path, f.SHA256)
			if hex.EncodeToString(leaf) != c.Leaves[i] {
				t.Fatalf("%s: leaf %d differs", c.Name, i)
			}
		}
		root, err := Root(c.Manifest)
		if err != nil || root != c.MerkleRoot || Validate(c.Manifest) != nil {
			t.Fatalf("%s: root %s err %v", c.Name, root, err)
		}
	}
}

func TestTamperChangesTheRoot(t *testing.T) {
	v := load(t)

	root, _ := Root(v.Tamper.Manifest)
	changed, _ := Root(v.Tamper.TamperedManifest)

	if root != v.Tamper.MerkleRoot || changed != v.Tamper.TamperedMerkleRoot {
		t.Fatal("tamper vector differs")
	}
}

func TestInvalidManifestsAreRefused(t *testing.T) {
	v := load(t)
	for _, c := range v.Invalid {
		if _, err := Parse(c.Manifest); err == nil {
			t.Fatalf("%s was accepted", c.Name)
		}
	}
	for _, p := range v.ExcludedPaths {
		if !Excluded[p] {
			t.Fatalf("%s is not excluded", p)
		}
	}
}
