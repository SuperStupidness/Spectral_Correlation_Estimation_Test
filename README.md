# Spectral Correlation Estimation Algorithm Tests

4 main tests:
- Validation/Accuracy ---> validation_test_example
- Cycle Leakage Test ---> cycle_leakage_test_example
- Speed and Memory ---> speed_memory_test_example
- Performance/Robustness (Cycle Frequency Detection) --> roc_test_example

Extra Functions:
- Cyclic Domain Plot for Extra Validation
- Spectral Coherence Validation
- Phase Structure Test (the validation test compares magnitudes only; this one checks the sign and phase of the estimate)
- Quick estimator and parameter recommendation based on N (signal length), max memory, max storage and max runtime in parameter selection example notebook

## Recommended Usage Order
1. Validation (including coherence and cyclic domain profile)

2. Speed and Memory test

3. Cycle Leakage Test and Window test

4. Performance/Robustness Test

5. Create profile in parameter selection example

## Available Algorithm Implemetations

- Strip Spectral Correlation Algorithm (SSCA) and FFT Accumulation Method (FAM) [1]
- Fast Spectral Correlation (FastSC) [2]
- Spectral Correlation Function using 2D FFT (Scf 2D FFT) [3]
- Sparse Strip Spectral Correlation Algorithm (S3CA) [4]

## Note

The FFT Accumulation Method (FAM) algorithm using wide mainlobe windows like flattop needs L = Np/8 instead of the recommended L = Np/4 to avoid cycle aliasing: with L = Np/4, images of each cyclic feature appear at fs/L either side of it.

FastSC python implementation is from: [RBFastSC](https://github.com/rodrigoel/RBFastSC) by Rodrigo Emanoel de Britto Andrade Barros

The [CSPBlog](https://cyclostationary.blog/) is also very good resources for implementing your own FAM and SSCA algorithms along with all the theory behind it. Here is the guide for [FAM](https://cyclostationary.blog/2018/06/01/csp-estimators-the-fft-accumulation-method/), [SSCA](https://cyclostationary.blog/2016/03/22/csp-estimators-the-strip-spectral-correlation-analyzer/), and why coherence is useful which is in SSCA guide.

For a more step by step guide for SSCA, check out: Eric April, “On the implementation of the strip spectral correlation
algorithm for cyclic spectrum estimation,” Tech. Rep., DEFENCE
RESEARCH ESTABLISHMENT OTTAWA (ONTARIO), 1994.

## General Findings
Best estimators, Np parameter, hop size, design parameters like type of window used and how to get Power Spectral Density (PSD) for coherence calculation change with signal length and types of signal. 

We recommend using the parameter selection example notebook for estimators and parameters recommendation based on your constraints: signal of interest, signal length, maximum allowed memory, runtime and storage per coherence calculation. We have pre benchmarked the estimators (SSCA, FAM, Fast SCP) at all Np (N/Np >= 16, N = 4096 and 8192), hop sizes (if available), coherence calculations (PSD using a=0, Barlett method, Welch, Daniell) and windows (scipy windows). The speed and memory values are results on a Linux (Mint 22.3 Cinnamon) laptop with i5 1235U and 16GB of RAM. If you want to calibrate those results to your hardware setup, we provided a calibrate function in section 6.4 at the bottom of parameter selection example notebook.

Estimators that do not calculate the full principal SCD domain like (FastSC, Zoom SSCA, zoom FAM) are not included and will be compared using a different set of tests. (Coming soon)

## Updates

20/12/2026

- Create parameter selection example notebook that recommends estimators and parameters (Np, hop size, PSD used for coherence calculation)
- Include pre benchmarked result json for recommendation notebook 
- Recommend ipywidgets and widgetsnbextension for parameter selection notebook

04/11/2026

- Add Pareto fronts at N = 1024, 4096, 8192 and 16384 to the gallery.
- Add resolution test and window resolution test to the gallery.

15/08/2026

- README Update. Add references.

26/03/2026:

- Update README with gallery

## References

1. R. S. Roberts, W. A. Brown and H. H. Loomis, "Computationally efficient algorithms for cyclic spectral analysis," in IEEE Signal Processing Magazine, vol. 8, no. 2, pp. 38-49, April 1991, doi: 10.1109/79.81008.

2. Jérôme Antoni, Ge Xin, Nacer Hamzaoui,
Fast computation of the spectral correlation,
Mechanical Systems and Signal Processing, Volume 92, 2017,
Pages 248-277,
ISSN 0888-3270,
https://doi.org/10.1016/j.ymssp.2017.01.011.
(https://www.sciencedirect.com/science/article/pii/S0888327017300134)

3. T. Shevgunov and E. Efimov, "Two-dimensional FFT Algorithm for Estimating Spectral Correlation Function of Cyclostationary Random Processes," 2019 Signal Processing Symposium (SPSympo), Krakow, Poland, 2019, pp. 216-220, doi: 10.1109/SPS.2019.8881963.

4. C. J. Li, R. Rademacher, D. Boland, C. T. Jin, C. M. Spooner and P. H. W. Leong, "S 3 CA: A Sparse Strip Spectral Correlation Analyzer," in IEEE Signal Processing Letters, vol. 31, pp. 646-650, 2024, doi: 10.1109/LSP.2024.3364062.

## Gallery

*Validation*

![SSCA Validation](/fig/ssca_validation_1024.png)
![SSCA Validation](/fig/ssca_validation_8192.png)
![SSCA Validation](/fig/ssca_validation_65536.png)
![SSCA Validation](/fig/ssca_validation_524288.png)

*Cycle Leakage Test*

![SSCA Cycle Leakage](/fig/ssca_cycle_leakage_test.png)

*Speed and Memory*

![Speed Test](/fig/all_algo_benchmark.png)
![Memory Test](/fig/memory_test.png)

*Performance Test*

![Performance Test](/fig/ssca_roc_test.png)

*Pareto Front at Different Signal Lengths*

![Pareto Front N = 1024](/fig/pareto_front_N1024.png)
![Pareto Front N = 4096](/fig/pareto_front_N4096.png)
![Pareto Front N = 8192](/fig/pareto_front_N8192.png)
![Pareto Front N = 16384](/fig/pareto_front_N16384.png)

*Coherence Validation*

![SSCA Coherence Validation](/fig/ssca_coh_validation_1024.png)
![SSCA Coherence Validation](/fig/ssca_coh_validation_8192.png)
![SSCA Coherence Validation](/fig/ssca_coh_validation_65536.png)
![SSCA Coherence Validation](/fig/ssca_coh_validation_262144.png)

*Cyclic Domain Profile Test*

![SSCA CDP](/fig/cdp_test.png)

*Window Test (Extended Cycle Leakage Test)*

![SSCA Window Test](/fig/ssca_window_test.png)

*Resolution Test*

![SSCA Resolution Test](/fig/ssca_resolution_test.png)

*Window Resolution Test*

![SSCA Window Resolution Test](/fig/ssca_window_resolution_test.png)

*Extended Validation Test*

![SSCA Extended Validation](/fig/ssca_extended_validation_test.png)

