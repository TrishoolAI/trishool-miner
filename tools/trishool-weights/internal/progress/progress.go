// Package progress prints one status line to stderr every few seconds: bytes and files done of
// the total, and throughput. It never prints keys, links or tokens (it only has counters).
package progress

import (
	"fmt"
	"io"
	"sync"
	"sync/atomic"
	"time"

	"github.com/TrishoolAI/trishool-miner/tools/trishool-weights/internal/guard"
)

type Reporter struct {
	Out        io.Writer
	Label      string
	totalBytes atomic.Int64
	totalFiles atomic.Int64
	bytes      atomic.Int64
	files      atomic.Int64
	start      time.Time
	stop       chan struct{}
	wg         sync.WaitGroup
}

// SetTotals may be called while the reporter prints.
func (r *Reporter) SetTotals(bytes, files int64) {
	r.totalBytes.Store(bytes)
	r.totalFiles.Store(files)
}

func (r *Reporter) Add(n int64)  { r.bytes.Add(n) }
func (r *Reporter) FileDone()    { r.files.Add(1) }
func (r *Reporter) Bytes() int64 { return r.bytes.Load() }

func (r *Reporter) Start(every time.Duration) {
	r.start = time.Now()
	r.stop = make(chan struct{})
	r.wg.Add(1)
	guard.Go(func() error {
		defer r.wg.Done()
		t := time.NewTicker(every)
		defer t.Stop()
		for {
			select {
			case <-t.C:
				r.line()
			case <-r.stop:
				return nil
			}
		}
	}, nil) // a broken progress line must not stop a push
}

func (r *Reporter) Stop() {
	if r.stop != nil {
		close(r.stop)
		r.wg.Wait()
	}
	r.line()
}

func (r *Reporter) line() {
	if r.Out == nil {
		return
	}
	secs := time.Since(r.start).Seconds()
	rate := 0.0
	if secs > 0 {
		rate = float64(r.bytes.Load()) / secs / 1e6
	}
	fmt.Fprintf(r.Out, "%s %s / %s · %d/%d files · %.0f MB/s\n", r.Label,
		human(r.bytes.Load()), human(r.totalBytes.Load()), r.files.Load(), r.totalFiles.Load(), rate)
}

func human(n int64) string {
	const unit = 1024
	if n < unit {
		return fmt.Sprintf("%d B", n)
	}
	div, exp := int64(unit), 0
	for m := n / unit; m >= unit; m /= unit {
		div *= unit
		exp++
	}
	return fmt.Sprintf("%.1f %ciB", float64(n)/float64(div), "KMGTPE"[exp])
}
