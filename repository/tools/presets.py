"""Named environment presets (recalib 20261024). Expanded into explicit env flags; manifests store the expansion."""
SETTING_A = ('--cloud_freq 20 --cloud_max_concurrency 4 --cloud_backhaul_mbps 50 --assign_before_decision '
             '--cdc_count_cloud_transfer --cloud_requires_edge_uplink --fix_cloud_load_obs')
PRESETS = {
    'settingA': SETTING_A,
    # setting C = setting A + edge-queue fix + deadline scale rho_D 5->10 + cloud concurrency K 4->2
    'settingC': SETTING_A + ' --fix_edge_queue --deadline_slack 10 --cloud_max_concurrency 2',
}
def expand(preset, env_flags=''):
    base = PRESETS[preset] if preset else ''
    return (base + ' ' + (env_flags or '')).strip()
