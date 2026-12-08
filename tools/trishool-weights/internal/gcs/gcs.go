// Package gcs uploads one object through a GCS resumable upload session, started from a
// platform-issued signed URL. Chunks are multiples of 256 KiB; after a network error the
// uploader asks GCS how much it has and resends only the rest. Session URIs and signed URLs are
// credentials: they never go into an error or a log line.
package gcs

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"
)

const Quantum = 256 * 1024

// ErrRefused: the signed URL or the session is no longer accepted (expired, revoked).
var ErrRefused = errors.New("gcs: upload refused (expired or revoked link)")

type Uploader struct {
	HTTP       *http.Client
	ChunkBytes int // a multiple of Quantum
	Retries    int
	Backoff    time.Duration
	Sleep      func(time.Duration)
}

func (u *Uploader) sleep(d time.Duration) {
	if u.Sleep != nil {
		u.Sleep(d)
		return
	}
	time.Sleep(d)
}

// Start opens a resumable session from a signed "start" URL and returns its session URI.
func (u *Uploader) Start(ctx context.Context, signedURL string) (string, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, signedURL, nil)
	if err != nil {
		return "", errors.New("gcs: bad signed url")
	}
	req.Header.Set("x-goog-resumable", "start")
	req.Header.Set("Content-Type", "application/octet-stream")
	resp, err := u.HTTP.Do(req)
	if err != nil {
		return "", fmt.Errorf("gcs start: %w", scrub(err))
	}
	resp.Body.Close()
	switch {
	case resp.StatusCode == http.StatusCreated || resp.StatusCode == http.StatusOK:
		if loc := resp.Header.Get("Location"); loc != "" {
			return loc, nil
		}
		return "", errors.New("gcs start: no session")
	case resp.StatusCode == 400 || resp.StatusCode == 401 || resp.StatusCode == 403:
		return "", ErrRefused
	default:
		return "", fmt.Errorf("gcs start: HTTP %d", resp.StatusCode)
	}
}

// Offset asks how many bytes the session holds; done is true when the object is complete.
func (u *Uploader) Offset(ctx context.Context, session string, total int64) (int64, bool, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPut, session, nil)
	if err != nil {
		return 0, false, errors.New("gcs: bad session")
	}
	req.Header.Set("Content-Range", fmt.Sprintf("bytes */%d", total))
	resp, err := u.HTTP.Do(req)
	if err != nil {
		return 0, false, fmt.Errorf("gcs status: %w", scrub(err))
	}
	resp.Body.Close()
	return committed(resp)
}

func committed(resp *http.Response) (int64, bool, error) {
	switch resp.StatusCode {
	case http.StatusOK, http.StatusCreated:
		return 0, true, nil
	case 308:
		r := resp.Header.Get("Range") // "bytes=0-N"; absent: nothing yet
		if r == "" {
			return 0, false, nil
		}
		end, err := strconv.ParseInt(r[strings.LastIndex(r, "-")+1:], 10, 64)
		if err != nil {
			return 0, false, errors.New("gcs: bad Range")
		}
		return end + 1, false, nil
	case 404, 410, 400, 401, 403:
		return 0, false, ErrRefused
	default:
		return 0, false, &retryable{resp.StatusCode}
	}
}

type retryable struct{ status int }

func (r *retryable) Error() string { return fmt.Sprintf("gcs: HTTP %d", r.status) }

// Upload sends the rest of the object: r yields the object from byte 0; what the session
// already holds is skipped (read and discarded), so a resumed run re-reads but never re-sends.
func (u *Uploader) Upload(ctx context.Context, session string, r io.Reader, total int64, sent func(int64)) error {
	offset, done, err := u.Offset(ctx, session, total)
	if err != nil {
		return err
	}
	if done {
		_, err := io.Copy(io.Discard, r)
		return err
	}
	if _, err := io.CopyN(io.Discard, r, offset); err != nil {
		return err
	}
	sent(offset)
	buf := make([]byte, u.ChunkBytes)
	for offset < total {
		n, err := io.ReadFull(r, buf)
		short := errors.Is(err, io.ErrUnexpectedEOF) || errors.Is(err, io.EOF)
		if err != nil && !short {
			return err
		}
		if short && offset+int64(n) != total {
			return errors.New("gcs: the object ended before its size")
		}
		chunk := buf[:n]
		start := offset
		for start < offset+int64(n) {
			next, err := u.put(ctx, session, chunk[start-offset:], start, total)
			if err != nil {
				return err
			}
			sent(next - start)
			start = next
		}
		offset = start
	}
	return nil
}

// put sends part (starting at byte `start`), retrying network errors; returns the committed offset.
func (u *Uploader) put(ctx context.Context, session string, part []byte, start, total int64) (int64, error) {
	var lastErr error
	for attempt := 0; attempt <= u.Retries; attempt++ {
		if attempt > 0 {
			u.sleep(u.Backoff << min(attempt-1, 6))
			// Ask what arrived: resend only from there.
			got, done, err := u.Offset(ctx, session, total)
			if errors.Is(err, ErrRefused) {
				return 0, err
			}
			if err == nil {
				if done {
					return start + int64(len(part)), nil
				}
				if got > start && got <= start+int64(len(part)) {
					part, start = part[got-start:], got
					if len(part) == 0 {
						return start, nil
					}
				}
			}
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodPut, session, bytes.NewReader(part))
		if err != nil {
			return 0, errors.New("gcs: bad session")
		}
		req.ContentLength = int64(len(part))
		req.Header.Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, start+int64(len(part))-1, total))
		resp, err := u.HTTP.Do(req)
		if err != nil {
			lastErr = scrub(err)
			continue
		}
		resp.Body.Close()
		got, done, err := committed(resp)
		if done {
			return start + int64(len(part)), nil
		}
		var retry *retryable
		if errors.As(err, &retry) {
			lastErr = err
			continue
		}
		if err != nil {
			return 0, err
		}
		if got <= start {
			lastErr = errors.New("gcs: no progress")
			continue
		}
		return got, nil
	}
	return 0, fmt.Errorf("gcs upload failed after retries: %w", lastErr)
}

// scrub drops the URL (a credential) from a transport error, keeping only what went wrong.
func scrub(err error) error {
	var ue interface{ Unwrap() error }
	if errors.As(err, &ue) {
		if inner := ue.Unwrap(); inner != nil {
			return inner
		}
	}
	return errors.New("network error")
}
