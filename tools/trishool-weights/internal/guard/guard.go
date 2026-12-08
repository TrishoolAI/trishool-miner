// Package guard is the one way this tool starts a goroutine (guardrail G1): a panic inside
// becomes an ordinary error for the caller, so the tool exits cleanly with "error: …" instead of
// a crash dump. The stack goes to stderr only when TRISHOOL_DEBUG=1.
package guard

import (
	"fmt"
	"os"
	"runtime/debug"
)

// Run calls fn; a panic in fn is returned as an error.
func Run(fn func() error) (err error) {
	defer func() {
		if r := recover(); r != nil {
			if os.Getenv("TRISHOOL_DEBUG") == "1" {
				os.Stderr.Write(debug.Stack())
			}
			err = fmt.Errorf("internal error: %v", r)
		}
	}()
	return fn()
}

// Go runs fn in a new goroutine under Run. onErr (may be nil) gets fn's error or its panic.
func Go(fn func() error, onErr func(error)) {
	go func() {
		if err := Run(fn); err != nil && onErr != nil {
			onErr(err)
		}
	}()
}
