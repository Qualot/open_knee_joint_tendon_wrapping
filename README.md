# open_knee_joint_tendon_wrapping
## (IN PREPARATION, OPENSOURCING)
Tendon length calculation considering tendon wrapping around knee bones SDF (Signed Distance Field)

The relevant study is as follows:   
Shinsuke Nakashima*, Yilun Sun, Julius Ambros, Robin Schregle, Christoph Rehekampff,    
Qi An, Atsushi Yamashita, and Tim C. Lueth.  
“Bio-inspired Open Ligamentous Knee Joint with Extended Pitch and Yaw Range of Motion.”  
*Bioinspiration & Biomimetics*, vol. 21, no. 5, 2026.  
https://doi.org/10.1088/1748-3190/aeb0ea

## Knee trajectory

Edit the `keyframes` in `run_simulation.py` to specify `(time, alpha, phi)`.
Times are in seconds and angles are in radians. Times must be strictly
increasing. `interpolate_knee_trajectory(keyframes, sample_dt=0.05)` linearly
interpolates both angles, includes every keyframe, and keeps the sampling
interval at or below `sample_dt`. The first keyframe is displayed at playback
start, regardless of its time value.

Pass the returned times and states as `sample_times` and `state_sequence` to
`run_tendon_simulation` for real-time playback. Computation is included in the
timing; if it takes too long, frames run late and a warning is printed. The
CSV includes a `time` column in this mode. Without `sample_times`, the existing
state-sequence and `sleep_dt` behavior is unchanged.


## Acknowledgements
The calculation utilizes the algorithm of Lloyd et al (2021). 

John E Lloyd, Francois Roewer-Despres, and Ian Stavness.   
“Muscle Path Wrapping on Arbitrary Surfaces.”   
IEEE Trans Biomed Eng. 2021 Feb;68(2):628-638.    
https://doi.org/10.1109/tbme.2020.3009922   
Epub 2021 Jan 20. PMID: 32746062.   
