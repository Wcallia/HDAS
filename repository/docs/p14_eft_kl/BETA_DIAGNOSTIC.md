# P14 beta=0.001 training-data diagnostic (not a gate input)

- Frozen beta = 0.001 from calibration 5787e4e / prereg f9c9404. Not recalibrated here.
- Training-generator seed 19911, 200 slots, CPU. Official checkpoints were only copied; updates ran on throwaway copies.
- 20001-20020 and 21001-21020 were not used.
- Official `vnrom_*.pt` files are empty OrderedDicts and were not loaded; actor and critic weights were loaded from copies of the official seed-1 snapshots.

## Why calibration hit the 1e-3 floor

S_PPO = 1.9237398862781417e-08, S_KL = D_KL(pi_EFT || U_legal) = 0.8390997030064447, beta_raw = 2.2926237244340516e-08, clamped to 0.001. The tiny S_PPO is a property of the initialized PPO surrogate (standardized advantages plus pi_theta = pi_EFT). It is not evidence that KL gradients remain zero after the actor leaves that point; the tables below report gradient norms, not just loss values.

## Snapshots (mean over 10 agents, first minibatch)

- init_zero: L_PPO=-1.96695e-09  KL=0  beta*KL=0  ||grad L_PPO||=0.245815  ||grad (beta*KL)||=5.10683e-20  ratio=2.315e-19  throwaway_step_dtheta=0.00895784
- seed1_slots_2000: L_PPO=-9.53674e-10  KL=0.0338992  beta*KL=3.38992e-05  ||grad L_PPO||=0.211682  ||grad (beta*KL)||=0.000722084  ratio=0.003783  throwaway_step_dtheta=0.0740973
- seed1_slots_4000: L_PPO=3.57628e-09  KL=0.110432  beta*KL=0.000110432  ||grad L_PPO||=0.362416  ||grad (beta*KL)||=0.00140450  ratio=0.007855  throwaway_step_dtheta=0.0845502
- seed1_slots_6000: L_PPO=6.91414e-09  KL=0.120542  beta*KL=0.000120542  ||grad L_PPO||=0.289314  ||grad (beta*KL)||=0.00125126  ratio=0.008911  throwaway_step_dtheta=0.0686302
- seed1_slots_8000: L_PPO=8.70228e-09  KL=0.119877  beta*KL=0.000119877  ||grad L_PPO||=0.192661  ||grad (beta*KL)||=0.00137490  ratio=0.010475  throwaway_step_dtheta=0.0821379

## Throwaway PPO updates from init

- update 0: L_PPO=-3.33786e-08  KL=0  ||grad L_PPO||=0.201874  ||grad (beta*KL)||=3.78494e-20  ratio=1.875e-19  epoch_mean_dtheta=0.00864051
- update 1: L_PPO=2.38419e-08  KL=7.35125e-06  ||grad L_PPO||=0.105645  ||grad (beta*KL)||=9.53285e-06  ratio=9.023e-05  epoch_mean_dtheta=0.0191192
- update 2: L_PPO=1.19209e-08  KL=1.88246e-05  ||grad L_PPO||=0.454129  ||grad (beta*KL)||=2.26307e-05  ratio=4.983e-05  epoch_mean_dtheta=0.0236502
- update 3: L_PPO=-4.76837e-09  KL=0.000140533  ||grad L_PPO||=0.393745  ||grad (beta*KL)||=5.91503e-05  ratio=0.0001502  (measured after previous epoch; no further epoch recorded)

This diagnostic does not enter the development-gate decision. Failed attempts (decision_masks kwargs; empty official vnrom load) are preserved under logs/diagnostics_beta/.
