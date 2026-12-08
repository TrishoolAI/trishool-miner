package guard

import (
	"errors"
	"strings"
	"testing"
)

func TestAPanicBecomesAnError(t *testing.T) {
	err := Run(func() error { panic("boom") })

	if err == nil || !strings.Contains(err.Error(), "internal error: boom") {
		t.Fatalf("got %v", err)
	}
}

func TestAnErrorPassesThrough(t *testing.T) {
	want := errors.New("plain")

	if err := Run(func() error { return want }); !errors.Is(err, want) {
		t.Fatalf("got %v", err)
	}
}

func TestAGoroutinePanicReachesItsHandler(t *testing.T) {
	got := make(chan error, 1)

	Go(func() error { panic("in a goroutine") }, func(err error) { got <- err })

	if err := <-got; err == nil || !strings.Contains(err.Error(), "in a goroutine") {
		t.Fatalf("got %v", err)
	}
}
