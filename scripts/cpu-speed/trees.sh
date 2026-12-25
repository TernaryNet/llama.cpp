# trees.sh: read by pc.sh and upstream.sh. Needs W (the directory of the trees), HERE (the directory of the patches) and OUT (the results).
#
# make_tree <name> <repository> <commit> <patches ...>: W/<name> is that commit with those patches. A tree of an earlier run is taken as it is only if its commit and every patch are the same as now, else it is made anew:
# W/<name>.as says what it was made of.
make_tree() {
    local n=$1 repo=$2 sha=$3 d=$W/$1 p as; shift 3
    as="$sha$(for p in "$@"; do printf ' %s:%s' "$p" "$(cksum < "$HERE/$p" | cut -d' ' -f1)"; done)"
    [ -d "$W/repo" ] || git init -q "$W/repo"
    [ -e "$d/CMakeLists.txt" ] && [ "$(cat "$d.as" 2> /dev/null)" = "$as" ] && return 0
    rm -f "$d.as"
    {
        [ ! -e "$d" ] || git -C "$W/repo" worktree remove --force "$d"
        git -C "$W/repo" worktree prune
        git -C "$W/repo" fetch -q --depth 1 "$repo" "$sha" && git -C "$W/repo" worktree add -q --detach "$d" "$sha"
    } 2>> "$OUT/logs/trees.txt" || { bad "no tree $n: $(tail -n 1 "$OUT/logs/trees.txt")"; return 1; }
    for p in "$@"; do git -C "$d" apply "$HERE/$p" 2>> "$OUT/logs/trees.txt" || { bad "$p does not apply to $n: $(tail -n 1 "$OUT/logs/trees.txt")"; return 1; }; done
    echo "$as" > "$d.as"
}
# what a tree is made of, the commit in 9 digits
made_of() { sed 's/^\(.\{9\}\)[0-9a-f]*/\1/' "$W/$1.as"; }
