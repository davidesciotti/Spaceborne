"""
LAST UPDATE: 2025-09-16

Script to run Spaceborne and compare the output against a specified set of benchmarks
More in detail, it performs the following operations:

1. Set a list of benchmark filenames (`bench_yaml_names`) to test the current
   branch/version of the code against.
2. For each benchmark:
   2a. Run Spaceborne using the corresponding .yaml file as cfg
   2b. Save the output as benchmark (just for the sake of comparing against the "real"
   benchmarks in {ROOT}/Spaceborne_bench/bench_set_output/*.npz)
   2c. Compare the output (`test`) against the benchmark



# OLD INSTRUCTIONS
1.  Decide on a branch/commit/version you wish to use as benchmark.
    Then, set `save_output_as_benchmark` to `True` in the config file and choose a
    unique benchmark filename. *Note that these options are in main.py, as of now*.
    Also, pay attention to all of the hardcoded configs in main.py, they need to match
    between the different versions you're testing.
2.  Make sure there's no FM-related section at the end of main.py, the code has to finish
    without errors.
3.  Run the code to generate the benchmark file and the associated yaml cfg file.
----------------------------------------------------------------------------------------
4.  Switch branch (for example) and make sure the hardcoded options in main.py are
    consistent with the benchmark version.
    4.1  In particular, in main.py, comment out the lines:
           # cfg['misc']['save_output_as_benchmark'] = ...
           # cfg['misc']['bench_filename'] = ...
    4.2  If you're testing the main branch, don't worry about
         config/example_config separation (UPDATE 15/05/2025: I removed example_config)
5.  Open this script and make sure you indicate the relevant benchmark file name
    in the `bench_names` list, then run it.
6.  If some configs are missing, check the benchmark .yaml file and manually paste them
    there, rather than adding hardcoded options in main.py.
# END OLD INSTRUCTIONS

NOTES
-  If all checks are run, the content of the tmp folder is deleted, preventing you
   to inspect the output files in more detail. In this case, simply stop the script
   at the end of test_main_script func, eg with
   `assert False, 'stop here'
-  You will likely have to manually edit the .yaml config files, i.e.
   {ROOT}/Spaceborne_bench/bench_set_output/*.yaml
   when you update the structure of the config file in the branch to be tested.
   BE CAREFUL NO TO INTRODUCE INCONSISTENCIES WITHT THE CORRESPONDING .npz
   (e.g., if config_0000.yaml has `SSC: False` you cannot change it to True, otherwise
   the code will prouce a `test` inconsistent with the config_0000.npz)
"""

import glob
import os
import subprocess
import sys
import time

import numpy as np
import yaml

# benchmark cfgs predate these renames: (section, old_key, new_key, {old_val: new_val})
CFG_RENAMES = [
    (
        'covariance',
        'which_b1g_in_resp',
        'ng_cov_gal_bias_model',
        {'from_input': 'linear_bias', 'from_HOD': 'HOD'},
    ),
    (
        'precision',
        'proj_gauss_integration_method',
        'proj_gauss_integration_method',
        {'levin': 'simps'},
    ),
    (
        'precision',
        'proj_nongauss_integration_method',
        'proj_nongauss_integration_method',
        {'levin': 'simps'},
    ),
    ('precision', 'use_KE_approximation', 'use_TH_approximation', {}),
]


def migrate_cfg(cfg):
    for section, old, new, val_map in CFG_RENAMES:
        if old in cfg[section]:
            val = cfg[section].pop(old)
            cfg[section][new] = val_map.get(val, val)

    # v2026.11.1 -> npair-data
    cfg['misc'].pop('version', None)  # pins the branch the bench was made on
    cfg['covariance'].setdefault('pair_counts', 'analytic')
    cfg['covariance'].setdefault('pair_counts_filename', None)
    if 'PyCCL' in cfg:
        cfg['precision']['use_default_ccl_k_a_grids'] = cfg.pop('PyCCL')[
            'use_default_k_a_grids'
        ]
    return cfg


def run_main_and_test_outputs(
    test_cfg_path,
    *,
    main_script_path,
    bench_path,
    bench_name,
    temp_output_filename,
    excluded_keys,
):
    # Run the main script with the test config
    # sys.executable: run main.py with the same interpreter (conda env) as this script
    subprocess.run(
        [sys.executable, main_script_path, '--config', test_cfg_path], check=True
    )

    # Load the benchmark output
    bench_data = np.load(f'{bench_path}/{bench_name}.npz', allow_pickle=True)

    # Load the test output
    test_data = np.load(f'{temp_output_filename}.npz', allow_pickle=True)

    keys_test = test_data.files
    keys_bench = bench_data.files

    # print keys not in common
    uncommon_keys = list(set(keys_test) ^ set(keys_bench))
    for key in uncommon_keys:
        key_in_test = '✅' if key in keys_test else '✖️'
        key_in_bench = '✅' if key in keys_bench else '✖️'
        print(f'{key:<15} \t\t in test: {key_in_test} \t in bench: {key_in_bench}')

    # test keys in common
    common_keys = list(set(keys_test) & set(keys_bench))
    common_keys.sort()
    print('\n')

    # compare outputs
    has_failed = False
    for key in common_keys:
        if key in excluded_keys:
            continue

        bench_arr = np.asarray(bench_data[key])
        test_arr = np.asarray(test_data[key])

        try:
            # Direct comparison (handles empty arrays automatically)
            np.testing.assert_allclose(
                actual=test_arr,
                desired=bench_arr,
                atol=0,
                rtol=1e-5,
                err_msg=f"{key} doesn't match the benchmark ❌",
            )
            print(f'{key:<30} matches the benchmark ✅')
        except ValueError as e:
            # Catch shape mismatches (e.g., one empty, one non-empty)
            print(f"Shape mismatch for '{key}': {e}")
            has_failed = True
        except (TypeError, AssertionError) as e:
            # Catch other errors (dtype mismatches, numerical differences)
            print(f'Comparison failed for {key}: {e}')
            has_failed = True
    if has_failed:
        print(f'\n Config {bench_name} failed one or more tests ☠️')
    return has_failed


# Paths
# DATA_ROOT = '/Users/davidesciotti/Documents/Work/Code'  # local
DATA_ROOT = '/data/sciotti/DATA'  # mileva
# DATA_ROOT = '/u/dsciotti/code'  # orlanth
# DATA_ROOT = '/home/cosmo/davide.sciotti/data'  # melodie

CODE_ROOT = '/home/sciotti/code'  # mileva
# CODE_ROOT = DATA_ROOT  # all the others

bench_path = f'{DATA_ROOT}/Spaceborne_jobs_IO/validate_vs_bench_set_v2026.11.1/output'

# run all tests...
bench_yaml_names = glob.glob(f'{bench_path}/*.npz')
bench_yaml_names = [os.path.basename(file) for file in bench_yaml_names]
bench_yaml_names = [bench_name.replace('.npz', '') for bench_name in bench_yaml_names]
bench_yaml_names.sort()


# run certain tests only...
# bench_yaml_names = bench_yaml_names[186:]

# slow_benchs = [
#     'config_0018',
#     ...,
# ]

# remove slow_benchs from bench_yaml_names
# for bench_name in slow_benchs:
#     if bench_name in bench_yaml_names:
#         bench_yaml_names.remove(bench_name)

# ... or run specific tests
# bench_yaml_names = [
#     'config_0006',
#     'config_0007',
#     'config_0008',
#     'config_0009',
#     'config_0010',
#     'config_0011',
#     'config_0012',
#     'config_0013',
# ]

start_time = time.perf_counter()

main_script_path = f'{CODE_ROOT}/Spaceborne/main.py'
temp_output_filename = f'{DATA_ROOT}/Spaceborne_bench/tmp/test_file'
temp_output_folder = os.path.dirname(temp_output_filename)
os.makedirs(temp_output_folder, exist_ok=True)
excluded_keys = ['backup_cfg', 'metadata']

# set the working directory to the main script path
# %cd main_script_path.rstrip('/main.py')
os.chdir(os.path.dirname(main_script_path))

if os.path.exists(f'{temp_output_filename}.npz'):
    message = (
        f'{temp_output_filename}.npz already exists, most likely '
        'from a previous failed test. Do you want to overwrite it? y/n: '
    )
    if input(message) != 'y':
        print('Exiting...')
        sys.exit()
    else:
        os.remove(f'{temp_output_filename}.npz')

mismatched, crashed = [], []
for bench_name in bench_yaml_names:
    print(f'\n\n🧪🧪🧪 Testing {bench_name} 🧪🧪🧪...\n')

    # ! update the cfg file to avoid overwriting the benchmarks
    # Load the benchmark config
    with open(f'{bench_path}/{bench_name}.yaml') as f:
        cfg = yaml.safe_load(f)
    cfg = migrate_cfg(cfg)

    # Update config for the test run
    cfg['misc']['save_output_as_benchmark'] = True
    cfg['misc']['bench_filename'] = temp_output_filename
    # just to make sure I don't overwrite any output files
    cfg['misc']['output_path'] = temp_output_folder

    # Save the updated test config
    test_cfg_path = f'{temp_output_folder}/test_config.yaml'
    with open(test_cfg_path, 'w') as f:
        yaml.safe_dump(cfg, f, default_flow_style=False, sort_keys=False)

    # ! run the actual test; a crash is recorded and the loop moves on
    try:
        if run_main_and_test_outputs(
            test_cfg_path,
            main_script_path=main_script_path,
            bench_path=bench_path,
            bench_name=bench_name,
            temp_output_filename=temp_output_filename,
            excluded_keys=excluded_keys,
        ):
            mismatched.append(bench_name)
    except Exception as e:  # noqa: BLE001
        print(f'\n💥 Config {bench_name} crashed: {e!r}')
        crashed.append(bench_name)

    # delete the output test files in tmp folder
    for file_path in glob.glob(f'{temp_output_folder}/*'):
        if os.path.isfile(file_path):
            os.remove(file_path)


print(f'\nAll tests run in {(time.perf_counter() - start_time) / 60:.2f} m ☑️')
n_ok = len(bench_yaml_names) - len(mismatched) - len(crashed)
print(f'{n_ok}/{len(bench_yaml_names)} configs match the benchmark')
print(f'☠️ {len(mismatched)} mismatched: {mismatched}')
print(f'💥 {len(crashed)} crashed: {crashed}')
