// trishool-weights: the admin push tool for model weights (CONTRACT §10).
//
//	trishool-weights push --model <id> --from <org/repo@commit | dir>
//	trishool-weights fingerprint --from <org/repo@commit | dir> [--upload --model <id>]
//	trishool-weights bench [--size-mib 1024] [--file <path>]
//
// Secrets come only from the environment (TRISHOOL_ADMIN_KEY, HF_TOKEN) and are never printed.
package main

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"time"

	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/gcs"
	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/guard"
	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/platform"
	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/progress"
	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/push"
	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/source"
	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/wenc"
)

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	err := guard.Run(func() error {
		switch os.Args[1] {
		case "push":
			return runPush(ctx, os.Args[2:])
		case "fingerprint":
			return runFingerprint(ctx, os.Args[2:])
		case "bench":
			return runBench(os.Args[2:])
		}
		usage()
		return nil
	})
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: trishool-weights push|fingerprint|bench [flags] (-h for flags)")
	os.Exit(2)
}

func defaultStateDir() string {
	base, err := os.UserConfigDir()
	if err != nil {
		base = "."
	}
	return filepath.Join(base, "trishool-weights", "state")
}

func httpClient() *http.Client {
	// No overall timeout: a file upload can take hours. Each connection still has its limits.
	return &http.Client{Transport: &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		TLSHandshakeTimeout:   15 * time.Second,
		ResponseHeaderTimeout: 2 * time.Minute,
		MaxIdleConnsPerHost:   16,
	}}
}

func openSource(from string, client *http.Client) (source.Source, error) {
	base := os.Getenv("TRISHOOL_HF_BASE")
	if base == "" {
		base = "https://huggingface.co"
	}
	return source.Parse(from, client, base, os.Getenv("HF_TOKEN"))
}

func platformClient(client *http.Client, base string) (*platform.Client, error) {
	key := os.Getenv("TRISHOOL_ADMIN_KEY")
	if key == "" {
		return nil, errors.New("TRISHOOL_ADMIN_KEY is not set (an admin key with weights.push)")
	}
	if base == "" {
		return nil, errors.New("--platform (or TRISHOOL_PLATFORM_URL) is required")
	}
	return &platform.Client{Base: base, Key: key, HTTP: client}, nil
}

func runPush(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("push", flag.ExitOnError)
	model := fs.String("model", "", "model id on the platform")
	from := fs.String("from", "", "org/repo@<40-hex commit> or a local folder")
	base := fs.String("platform", os.Getenv("TRISHOOL_PLATFORM_URL"), "platform API base URL")
	parallel := fs.Int("parallel", 4, "files at once")
	chunkMiB := fs.Int("chunk-mib", wenc.DefaultChunkSize>>20, "wenc chunk size in MiB")
	uploadMiB := fs.Int("upload-chunk-mib", 16, "GCS upload chunk in MiB")
	stateDir := fs.String("state-dir", defaultStateDir(), "where a stopped push keeps its resume state (mode 0600)")
	quiet := fs.Bool("quiet", false, "no progress lines")
	fs.Parse(args)
	if *model == "" || *from == "" {
		return errors.New("--model and --from are required")
	}
	client := httpClient()
	src, err := openSource(*from, client)
	if err != nil {
		return err
	}
	plat, err := platformClient(client, *base)
	if err != nil {
		return err
	}
	rep := &progress.Reporter{Label: "push"}
	if !*quiet {
		rep.Out = os.Stderr
		rep.Start(5 * time.Second)
	}
	up := &gcs.Uploader{HTTP: client, ChunkBytes: *uploadMiB << 20, Retries: 8, Backoff: time.Second}
	res, err := push.Push(ctx, push.Options{ModelID: *model, ChunkSize: *chunkMiB << 20, Parallel: *parallel, StateDir: *stateDir, Progress: rep}, src, plat, up)
	rep.Stop()
	if err != nil {
		return err
	}
	return json.NewEncoder(os.Stdout).Encode(res)
}

func runFingerprint(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("fingerprint", flag.ExitOnError)
	from := fs.String("from", "", "org/repo@<40-hex commit> or a local folder")
	parallel := fs.Int("parallel", 4, "files hashed at once")
	upload := fs.Bool("upload", false, "send the manifest and root to the platform")
	model := fs.String("model", "", "model id (with --upload)")
	base := fs.String("platform", os.Getenv("TRISHOOL_PLATFORM_URL"), "platform API base URL")
	fs.Parse(args)
	client := httpClient()
	src, err := openSource(*from, client)
	if err != nil {
		return err
	}
	rep := &progress.Reporter{Out: os.Stderr, Label: "fingerprint"}
	rep.Start(5 * time.Second)
	files, root, err := push.Fingerprint(ctx, src, *parallel, rep)
	rep.Stop()
	if err != nil {
		return err
	}
	out := platform.Fingerprint{ModelID: *model, Source: src.Name(), Manifest: files, MerkleRoot: root}
	if *upload {
		plat, err := platformClient(client, *base)
		if err != nil {
			return err
		}
		if *model == "" {
			return errors.New("--upload needs --model")
		}
		if err := plat.Fingerprint(ctx, out); err != nil {
			return err
		}
	}
	return json.NewEncoder(os.Stdout).Encode(out)
}

// runBench measures the local pipeline (read, SHA-256, wenc encrypt) on one file: the part of a
// push this machine controls. Network upload speed is the link's, not the tool's.
func runBench(args []string) error {
	fs := flag.NewFlagSet("bench", flag.ExitOnError)
	sizeMiB := fs.Int64("size-mib", 1024, "size of the generated test file")
	file := fs.String("file", "", "an existing file to read instead")
	chunkMiB := fs.Int("chunk-mib", wenc.DefaultChunkSize>>20, "wenc chunk size in MiB")
	fs.Parse(args)
	path := *file
	if path == "" {
		tmp, err := os.CreateTemp("", "trishool-bench-*.bin")
		if err != nil {
			return err
		}
		defer os.Remove(tmp.Name())
		if _, err := io.CopyN(tmp, rand.Reader, *sizeMiB<<20); err != nil {
			return err
		}
		tmp.Close()
		path = tmp.Name()
	}
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	info, _ := f.Stat()
	key, salt := make([]byte, 32), make([]byte, 16)
	if _, err := rand.Read(key); err != nil {
		return err
	}
	if _, err := rand.Read(salt); err != nil {
		return err
	}
	start := time.Now()
	if _, err := wenc.Encrypt(io.Discard, f, info.Size(), key, salt, "bench", "bench.bin", *chunkMiB<<20); err != nil {
		return err
	}
	secs := time.Since(start).Seconds()
	_, err = fmt.Printf("{\"bytes\": %d, \"seconds\": %.3f, \"mb_per_s\": %.0f}\n", info.Size(), secs, float64(info.Size())/secs/1e6)
	return err
}
