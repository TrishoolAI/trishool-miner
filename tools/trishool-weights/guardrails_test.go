// Guardrails G1 and G2 for this tool (research TEST-PLAN §5a), as tests so `make check` fails on
// a new gap: G1, no `go` statement outside internal/guard; G2, no call whose error result is
// dropped, apart from a short allow-list. Each check is also run on a bad sample to prove it bites.
package main

import (
	"go/ast"
	"go/importer"
	"go/parser"
	"go/token"
	"go/types"
	"io/fs"
	"path/filepath"
	"strings"
	"testing"
)

// sourcePackages: every non-test package folder of this module (dir -> files).
func sourcePackages(t *testing.T) map[string][]string {
	t.Helper()
	pkgs := map[string][]string{}
	err := filepath.WalkDir(".", func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if strings.HasSuffix(path, ".go") && !strings.HasSuffix(path, "_test.go") {
			pkgs[filepath.Dir(path)] = append(pkgs[filepath.Dir(path)], path)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return pkgs
}

// ---- G1 -----------------------------------------------------------------------------------

func unguardedGo(fset *token.FileSet, file *ast.File) []string {
	var out []string
	ast.Inspect(file, func(n ast.Node) bool {
		if g, ok := n.(*ast.GoStmt); ok {
			out = append(out, fset.Position(g.Pos()).String())
		}
		return true
	})
	return out
}

func TestG1EveryGoroutineGoesThroughTheCrashGuard(t *testing.T) {
	fset := token.NewFileSet()
	var bad []string
	for dir, files := range sourcePackages(t) {
		if dir == filepath.Join("internal", "guard") {
			continue // the one place allowed to say `go`
		}
		for _, path := range files {
			file, err := parser.ParseFile(fset, path, nil, 0)
			if err != nil {
				t.Fatal(err)
			}
			bad = append(bad, unguardedGo(fset, file)...)
		}
	}
	if len(bad) > 0 {
		t.Fatalf("goroutines started without guard.Go: %v", bad)
	}
}

func TestG1CheckCatchesABadSample(t *testing.T) {
	fset := token.NewFileSet()
	file, _ := parser.ParseFile(fset, "bad.go", "package x\nfunc f() { go func() {}() }\n", 0)

	if len(unguardedGo(fset, file)) != 1 {
		t.Fatal("the G1 check missed a bare go statement")
	}
}

// ---- G2 -----------------------------------------------------------------------------------

// Calls whose error may be dropped: writes that cannot fail in practice or whose failure the
// next step reports anyway. Keep this short.
var allowDropped = map[string]bool{
	"fmt.Fprintf":                     true, // progress / usage lines to stderr
	"fmt.Fprintln":                    true,
	"(*os.File).Close":                true, // read paths: a close error cannot lose data
	"(io.ReadCloser).Close":           true,
	"(io.Closer).Close":               true,
	"(*os.File).Write":                true, // the debug stack in guard
	"(net/http.ResponseWriter).Write": true,
	"(hash.Hash).Write":               true, // documented never to fail
	"(*flag.FlagSet).Parse":           true, // ExitOnError: it exits itself
	"os.Remove":                       true, // temp files in bench
}

func callName(info *types.Info, call *ast.CallExpr) string {
	switch fn := call.Fun.(type) {
	case *ast.SelectorExpr:
		if sel := info.Selections[fn]; sel != nil {
			return "(" + types.TypeString(sel.Recv(), nil) + ")." + fn.Sel.Name
		}
		if obj := info.Uses[fn.Sel]; obj != nil && obj.Pkg() != nil {
			return obj.Pkg().Path() + "." + obj.Name()
		}
	case *ast.Ident:
		if obj := info.Uses[fn]; obj != nil && obj.Pkg() != nil {
			return obj.Pkg().Path() + "." + obj.Name()
		}
	}
	return "?"
}

func returnsError(info *types.Info, call *ast.CallExpr) bool {
	tv, ok := info.Types[call]
	if !ok {
		return false
	}
	errType := types.Universe.Lookup("error").Type()
	switch r := tv.Type.(type) {
	case *types.Tuple:
		return r.Len() > 0 && types.Identical(r.At(r.Len()-1).Type(), errType)
	default:
		return tv.Type != nil && types.Identical(tv.Type, errType)
	}
}

// droppedErrors: calls used as statements (plain, defer or go) whose error result is ignored.
func droppedErrors(fset *token.FileSet, files []*ast.File, info *types.Info) []string {
	var out []string
	check := func(call *ast.CallExpr) {
		if call == nil || !returnsError(info, call) {
			return
		}
		if name := callName(info, call); !allowDropped[name] {
			out = append(out, fset.Position(call.Pos()).String()+" "+name)
		}
	}
	for _, f := range files {
		ast.Inspect(f, func(n ast.Node) bool {
			switch s := n.(type) {
			case *ast.ExprStmt:
				if c, ok := s.X.(*ast.CallExpr); ok {
					check(c)
				}
			case *ast.DeferStmt:
				check(s.Call)
			}
			return true
		})
	}
	return out
}

var sharedImporter types.Importer

func typeCheck(t *testing.T, fset *token.FileSet, files []*ast.File, path string) *types.Info {
	t.Helper()
	info := &types.Info{Types: map[ast.Expr]types.TypeAndValue{}, Uses: map[*ast.Ident]types.Object{}, Selections: map[*ast.SelectorExpr]*types.Selection{}}
	if sharedImporter == nil {
		sharedImporter = importer.ForCompiler(fset, "source", nil) // caches the standard library
	}
	conf := types.Config{Importer: sharedImporter}
	if _, err := conf.Check(path, fset, files, info); err != nil {
		t.Fatalf("type check %s: %v", path, err)
	}
	return info
}

// One FileSet for every type check, so the shared importer's cache stays valid.
var g2Files = token.NewFileSet()

func TestG2NoErrorIsDroppedSilently(t *testing.T) {
	fset := g2Files
	var bad []string
	for dir, paths := range sourcePackages(t) {
		var files []*ast.File
		for _, p := range paths {
			f, err := parser.ParseFile(fset, p, nil, parser.ParseComments)
			if err != nil {
				t.Fatal(err)
			}
			files = append(files, f)
		}
		info := typeCheck(t, fset, files, "github.com/TrishoolAI/trishool-miner/tools/trishool-weights/"+filepath.ToSlash(dir))
		bad = append(bad, droppedErrors(fset, files, info)...)
	}
	if len(bad) > 0 {
		t.Fatalf("errors dropped (handle them, or `_ =` with a reason): %v", bad)
	}
}

func TestG2CheckCatchesABadSample(t *testing.T) {
	fset := g2Files
	src := "package x\nimport \"os\"\nfunc f() { os.Chdir(\"/\"); defer os.Setenv(\"a\", \"b\") }\n"
	file, _ := parser.ParseFile(fset, "bad.go", src, 0)
	info := typeCheck(t, fset, []*ast.File{file}, "x")

	if got := droppedErrors(fset, []*ast.File{file}, info); len(got) != 2 {
		t.Fatalf("the G2 check found %v", got)
	}
}
