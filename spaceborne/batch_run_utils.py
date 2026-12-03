import os
import subprocess
import time
from copy import deepcopy

import yaml


def create_paths(ROOT, job_name, sb_root_subpath='Spaceborne'):
    sb_root_path = f'{ROOT}/{sb_root_subpath}'
    io_path = f'{ROOT}/DATA/Spaceborne_jobs_IO/{job_name}'
    configs_path = f'{io_path}/generated_configs'
    return {
        'sb_root_path': sb_root_path,
        'configs_path': configs_path,
        'io_path': io_path,
    }


def assert_repo_branch(repo_path: str, expected_branch: str) -> None:
    is_git_repo = subprocess.run(
        ['git', '-C', repo_path, 'rev-parse', '--is-inside-work-tree'],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    if is_git_repo != 'true':
        raise RuntimeError(f'{repo_path} is not a git repository')

    current_branch = subprocess.run(
        ['git', '-C', repo_path, 'rev-parse', '--abbrev-ref', 'HEAD'],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    if current_branch == 'HEAD':  # detached, e.g. checked out on a tag
        current_branch = subprocess.run(
            ['git', '-C', repo_path, 'describe', '--tags', '--exact-match'],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    if current_branch != expected_branch:
        raise RuntimeError(
            f'Repo at {repo_path} is on branch "{current_branch}", '
            f'expected "{expected_branch}".'
        )


def generate_zipped_configs(base_config: dict, changes_list: list[dict]) -> list:
    """Apply changes to a base config and return the list of resulting configs."""
    configs = []

    def apply_changes(target_dict, changes_dict):
        for key, value in changes_dict.items():
            if isinstance(value, dict):
                if key not in target_dict or not isinstance(target_dict[key], dict):
                    if key in target_dict:
                        print(f'Warning: Overwriting non-dict value at key "{key}"')
                    target_dict[key] = {}
                apply_changes(target_dict[key], value)
            else:
                target_dict[key] = value
                
    for change_set in changes_list:
        config = deepcopy(base_config)

        apply_changes(config, change_set)
        configs.append(config)

    return configs


def save_configs_to_yaml(configs: list, filenames: list) -> None:
    """Save each config to a YAML file with the provided filenames."""
    assert len(configs) == len(filenames), (
        'Number of configs must match number of filenames'
    )

    for config, path in zip(configs, filenames, strict=True):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            yaml.safe_dump(config, f, default_flow_style=False, sort_keys=False)


PLACEHOLDERS = ('UNSET', 'TBD')  # '_UNUSED' is allowed: key deliberately not read


def find_placeholders(cfg, prefix: str = '') -> list[str]:
    """Return the dotted keys whose value is still a placeholder (_UNSET, _TBD)."""
    if isinstance(cfg, dict):
        items = cfg.items()
    elif isinstance(cfg, list):
        items = enumerate(cfg)
    else:
        return []
    bad = []
    for k, v in items:
        key = f'{prefix}{k}'
        if isinstance(v, str) and v.lstrip('_') in PLACEHOLDERS:
            bad.append(key)
        else:
            bad += find_placeholders(v, f'{key}.')
    return bad


def check_no_placeholders(yaml_files: list[str]) -> None:
    """Raise if any of the YAML configs still contains a placeholder value."""
    errors = []
    for path in yaml_files:
        with open(path) as f:
            bad = find_placeholders(yaml.safe_load(f))
        if bad:
            errors.append(f'{path}:\n    ' + '\n    '.join(bad))
    if errors:
        raise ValueError('Unfilled placeholder keys:\n' + '\n'.join(errors))


def run_spaceborne(
    yaml_files: list[str],
    sb_root_path: str,
    continue_on_error: bool,
    skip_existing: bool = False,
    allow_placeholders: bool = False,
) -> None:
    """Run Spaceborne for a list of YAML config paths.

    If continue_on_error is True, a failing job won't stop the run; the
    failed configs are collected and printed together at the end.

    If skip_existing is True, a config whose benchmark output (the sibling
    `.npz`, i.e. the yaml path with the extension swapped) already exists is
    skipped instead of re-run.

    Unless allow_placeholders is True, all configs are checked before the first
    job starts, and the run aborts if any value is still a placeholder ('_UNSET',
    '_TBD', with or without leading underscores). Use '_UNUSED' for keys that the
    run deliberately does not read.
    """
    if not allow_placeholders:
        check_no_placeholders(yaml_files)

    original_dir = os.getcwd()
    os.chdir(sb_root_path)
    failed: list[str] = []

    now = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
    print(
        f'🚜🚜🚜 {now} - Starting Spaceborne jobs for {len(yaml_files)} configs 🚜🚜🚜'
    )

    try:
        for path in yaml_files:
            if skip_existing and os.path.exists(os.path.splitext(path)[0] + '.npz'):
                print(f'\n⏭️ Output exists, skipping config:\n{path}')
                continue
            now = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
            print(f'\n🚜 {now} - Running job with config: 🚜\n{path}')
            try:
                subprocess.run(
                    ['python', '-u', 'main.py', '--config', path], check=True
                )
            except subprocess.CalledProcessError as exc:
                if not continue_on_error:
                    raise
                print(
                    f'\n❌ Job failed (exit code {exc.returncode}) for config:\n{path}'
                )
                failed.append(path)
    finally:
        os.chdir(original_dir)

    if failed:
        print(f'\n❌❌❌ {len(failed)} config(s) failed:')
        for path in failed:
            print(f'  - {path}')

    now = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
    print(f'\n🚜🚜🚜 {now} - Finished Spaceborne jobs 🚜🚜🚜')
