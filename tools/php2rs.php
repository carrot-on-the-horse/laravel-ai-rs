<?php
// Drafts a Rust test file from a Pest test file: PHP array literals become json!-style
// literals, test('...') blocks become #[laravel::test] fns. The draft is then finished by hand.
// Usage: php tools/php2rs.php path/to/SomeTest.php > tests/some.rs

$src = file_get_contents($argv[1]);
$tokens = token_get_all($src);
$out = '';
$stack = []; // each '[' => ['isMap' => bool, 'start' => position in $out]

// Pre-scan: for each '[' find whether a top-level '=>' occurs before its matching ']'.
$isMap = [];
$open = [];
foreach ($tokens as $i => $t) {
    $text = is_array($t) ? $t[1] : $t;
    if ($text === '[' ) { $open[] = [$i, 0, false]; continue; }
    if ($text === '(' || $text === '{') { if ($open) $open[count($open)-1][1]++; continue; }
    if ($text === ')' || $text === '}') { if ($open) $open[count($open)-1][1]--; continue; }
    if (is_array($t) && $t[0] === T_DOUBLE_ARROW && $open && $open[count($open)-1][1] === 0) { $open[count($open)-1][2] = true; continue; }
    if ($text === ']') { [$j, , $m] = array_pop($open); $isMap[$j] = $m; }
}

$brackets = [];
foreach ($tokens as $i => $t) {
    if (! is_array($t)) {
        if ($t === '[') {
            $prev = $prevText ?? '';
            $indexing = $brackets === [] && ($prev === ']' || $prev === ')' || preg_match('/^\$\w+$/', $prev));
            $out .= ($brackets === [] && ! $indexing) ? 'json!(' : '';
            $brackets[] = [$isMap[$i] ?? false, $brackets === [] && ! $indexing, $indexing || ($brackets && end($brackets)[2])];
            $out .= ($isMap[$i] ?? false) ? '{' : '['; $prevText = '['; continue;
        }
        if ($t === ']') { [$m, $top] = array_pop($brackets); $out .= ($m ? '}' : ']').($top ? ')' : ''); $prevText = ']'; continue; }
        if (trim($t) !== '') $prevText = $t;
        $out .= $t; continue;
    }
    [$id, $text] = $t;
    if ($id !== T_WHITESPACE && $id !== T_COMMENT) $prevText = $text;
    if ($id === T_DOUBLE_ARROW && $brackets && end($brackets)[0]) { $out .= ':'; continue; }
    if ($id === T_CONSTANT_ENCAPSED_STRING && $text[0] === "'") {
        $inner = str_replace(["\\'", '"'], ["'", '\\"'], substr($text, 1, -1));
        $out .= '"'.$inner.'"'; continue;
    }
    if ($id === T_OPEN_TAG) continue;
    if ($id === T_VARIABLE) {
        $name = $text === '$this' ? 'self' : substr($text, 1);
        $j = $i + 1;
        while (isset($tokens[$j]) && is_array($tokens[$j]) && $tokens[$j][0] === T_WHITESPACE) $j++;
        $isAssign = ($tokens[$j] ?? null) === '=' && $brackets === [];
        $out .= ($isAssign ? 'let ' : '').$name; continue;
    }
    $out .= $text;
}

// test('name', function (): void {  ->  #[laravel::test] async fn name() {
$out = preg_replace_callback('/^(test|it)\(\s*"((?:[^"\\\\]|\\\\.)*)"\s*,\s*(?:async\s*)?function\s*\([^)]*\)\s*(?::\s*\w+\s*)?\{/m', function ($m) {
    $name = ($m[1] === 'it' ? 'it ' : '').stripslashes($m[2]);
    $fn = trim(preg_replace('/_+/', '_', preg_replace('/[^a-z0-9]+/', '_', strtolower($name))), '_');
    return "#[test]\nfn {$fn}() {";
}, $out);
$out = preg_replace_callback('/^\}\)((?:->.*?)?);$/ms', fn ($m) => $m[1] === '' ? '}' : "}\n/* PEST CHAIN (port by hand): {$m[1]} */", $out);
$rules = [
    '/expect\((.+?)\)->toBe\((.+)\);$/m' => 'assert_eq!($1, $2);',
    '/expect\((.+?)\)->toEqual\((.+)\);$/m' => 'assert_eq!($1, $2);',
    '/expect\((.+?)\)->toMatchArray\(/' => 'assert_subset(&$1, ',
    '/expect\((.+?)\)->not->toHaveKey\((.+?)\);/' => 'assert!($1.get($2).is_none());',
    '/expect\((.+?)\)->toHaveKey\((.+?)\);/' => 'assert!($1.get($2).is_some());',
    '/expect\((.+?)\)->toBeTrue\(\);/' => 'assert_eq!($1, true);',
    '/expect\((.+?)\)->toBeFalse\(\);/' => 'assert_eq!($1, false);',
    '/expect\((.+?)\)->toBeNull\(\);/' => 'assert!($1.is_null());',
    '/expect\((.+?)\)->toHaveCount\((.+?)\);/' => 'assert_eq!($1.len(), $2);',
    '/expect\\((.+?)\\)->toBe\\(/' => 'assert_eq!($1, ',
    '/expect\\((.+?)\\)->toEqual\\(/' => 'assert_eq!($1, ',
    '/expect\\((.+?)\\)->toEqualCanonicalizing\\(/' => 'assert_canonical_eq(&$1, ',
    '/expect\\((.+?)\\)->toHaveKeys\\(/' => 'assert_has_keys(&$1, ',
    '/expect\\((.+?)\\)->toContain\\(/' => 'assert_contains(&$1, ',
    '/->/' => '.',
    '/::/' => '::',
];
$out = preg_replace(array_keys($rules), array_values($rules), $out);
echo "// Drafted from {$argv[1]} by tools/php2rs.php; finish by hand.\n", $out;
