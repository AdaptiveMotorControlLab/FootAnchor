#!/usr/bin/env bash
# Shared run directories and command records for EMDB-2.

fail() {
    printf 'Error: %s\n' "$1" >&2
    exit 2
}

parse_run_options() {
    FORWARD=()
    while (( $# )); do
        case "$1" in
            --run-root)
                if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
                    fail "--run-root needs a path."
                fi
                RUN_ROOT="$2"
                shift
                ;;
            --run-root=*)
                RUN_ROOT="${1#*=}"
                [[ -n "$RUN_ROOT" ]] || fail "--run-root needs a path."
                ;;
            *) FORWARD+=("$1") ;;
        esac
        shift
    done
}

has_option() {
    local arg
    for arg in "${FORWARD[@]}"; do
        if [[ "$arg" == "$1" || "$arg" == "$1="* ]]; then return 0; fi
    done
    return 1
}

add_default() {
    if [[ -n "$2" ]] && ! has_option "$1"; then DEFAULTS+=("$1" "$2"); fi
}

add_default_sequences() {
    local sequence
    if ! has_option --sequence; then
        for sequence in "${SEQUENCES[@]}"; do DEFAULTS+=(--sequence "$sequence"); done
    fi
}

show_help_or_check_output() {
    if has_option --help || has_option -h; then
        "$@" --help
        printf '\nThe launcher sets --run-dir and accepts --run-root PATH to choose its parent.\n'
        exit 0
    fi
    if has_option --run-dir; then fail "Use --run-root with this launcher."; fi
}

option_value() {
    local option="$1"
    shift
    while (( $# )); do
        case "$1" in
            "$option") printf '%s\n' "${2-}"; return ;;
            "$option="*) printf '%s\n' "${1#*=}"; return ;;
        esac
        shift
    done
}

create_run_dir() {
    local root="$1" family="$2" name="$3" day timestamp
    read -r day timestamp < <(date '+%m%d %Y-%m-%d_%H%M%S') || return
    if [[ "$family" == frames ]]; then
        mkdir -p -- "$root" || return
        local run_dir="${root}/${name}_${timestamp}" run_number=1
        while ! mkdir -m 700 -- "$run_dir" 2>/dev/null; do
            [[ -e "$run_dir" || -L "$run_dir" ]] || fail "Could not create run directory: $run_dir"
            run_number=$((run_number + 1))
            run_dir="${root}/${name}_${run_number}_${timestamp}"
        done
        printf '%s\n' "$run_dir"
        return
    fi
    family="${root}/${family}_${day}"
    mkdir -p -- "$family" || return
    mktemp -d --suffix="_$timestamp" -- "$family/${name}_XXXXXX"
}

run_logged() {
    local folder="$1" launcher="$2" config option
    shift 2
    mkdir -p -- "$folder/source/evaluation"
    cp -- "$launcher" "$PROJECT_DIR/evaluation/_run_common.sh" "$folder/source/evaluation/"
    cp -R -- "$PROJECT_DIR/footanchor" "$folder/source/"
    cp -- "$PROJECT_DIR/pyproject.toml" "$folder/source/"
    for option in --motion-config --slam-config; do
        config="$(option_value "$option" "$@")"
        if [[ -f "$config" ]]; then cp -- "$config" "$folder/source/${option#--}.yaml"; fi
    done
    {
        printf '#!/usr/bin/env bash\nset -euo pipefail\n'
        printf 'cd %q\n' "$PWD"
        printf 'export PYTHONPATH=%q\n' "$PYTHONPATH"
        if [[ -v FOOTANCHOR_ASSETS ]]; then
            printf 'export FOOTANCHOR_ASSETS=%q\n' "$FOOTANCHOR_ASSETS"
        fi
        if [[ -v CUDA_VISIBLE_DEVICES ]]; then
            printf 'export CUDA_VISIBLE_DEVICES=%q\n' "$CUDA_VISIBLE_DEVICES"
        fi
        printf '%q ' "$@"
        printf '\n'
    } > "$folder/command.sh"
    if [[ "$(git -C "$PROJECT_DIR" rev-parse --show-toplevel 2>/dev/null)" == "$PROJECT_DIR" ]] &&
       git -C "$PROJECT_DIR" rev-parse HEAD > "$folder/source_revision.txt" 2>/dev/null; then
        git -C "$PROJECT_DIR" diff HEAD -- . > "$folder/source_changes.patch"
    else
        printf 'Source files are archived in source/.\n' > "$folder/source_revision.txt"
    fi
    printf 'Run folder: %s\n' "$folder"
    "$@" 2>&1 | tee "$folder/run.log"
}
