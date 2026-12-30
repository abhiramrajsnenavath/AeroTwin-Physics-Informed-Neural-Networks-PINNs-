# Week 3 – Day 5: Improved Boundary Sampling Experiment

## 1. Objective

The objective of this experiment was to improve the distribution of boundary collocation points used by the Physics-Informed Neural Network (PINN).

The existing Latin Hypercube Sampling (LHS) implementation generated boundary points by sampling four-dimensional points and assigning one coordinate to a boundary face.

The improved implementation independently applies Latin Hypercube Sampling to the three free dimensions of each boundary face. This aims to provide more balanced spatial and temporal coverage across all six faces of the three-dimensional domain.

## 2. Implementation

A new module, `scientific_ml/collocation_lhs_improved.py`, was created.

It implements three sampling functions:

- `sample_interior_points()`: Generates four-dimensional interior collocation points using LHS.
- `sample_initial_points()`: Generates three-dimensional spatial points and assigns time = 0.
- `sample_boundary_points()`: Divides points across six boundary faces and independently applies three-dimensional LHS sampling to the remaining free coordinates of each face.

The domain remains normalized to [0, 1] in all spatial dimensions and time.

The default sampling configuration is:

- Point category - Number of points 
- Interior - 512 
- Initial - 256 
- Boundary - 256 
- Total - 1,024 

## 3. Boundary Distribution Validation

The improved sampler was executed to verify the distribution of boundary points.

The resulting distribution was:

- Boundary face - Number of points 
- x = 0 - 43 
- x = 1 - 43
- y = 0 - 43 
- y = 1 - 43 
- z = 0 - 42 
- z = 1 - 42 
- **Total** - **256** 

All six boundary faces received approximately equal numbers of points.

The sampler also passed checks for tensor dimensions, coordinate ranges and reproducibility.

## 4. Training Configuration

The improved sampler was evaluated using the existing inverse PINN training pipeline.

The training configuration was kept consistent with the previous best experiment.

- Parameter - Configuration 
- Optimizer - Adam + L-BFGS 
- Adam epochs - 2,000 
- L-BFGS iterations - 200 
- Initial alpha - 0.005 
- Reference alpha (synthetic data) - 0.01 
- Physics loss weight - 1.0 
- Interior points - 512 
- Initial points - 256 
- Boundary points - 256 
- Random seed - 42 
- L-BFGS closure calls - 207 

A separate output directory was used to preserve the previous experiment's checkpoint.

## 5. Experimental Results

The improved sampling experiment completed successfully.

- Evaluation metric - Result 
- Estimated alpha - 0.0100375973 
- Reference alpha - 0.0100000000 
- Relative alpha error - 0.37597% 
- Validation MSE - 6.77863 K² 
- Validation MAE - 2.07858 K 
- Validation RMSE - 2.60358 K 

The estimated thermal diffusivity was close to the reference value used to generate the synthetic sensor dataset.

## 6. Comparison with Previous Best Experiment

The results were compared with the previous LHS + Adam + L-BFGS experiment using physics weight 1.0.

- Metric - Previous best - Improved boundary sampling 
- Alpha relative error - 0.0812% - 0.37597% 
- Validation MSE - 5.8873 K² - 6.77863 K² 
- Validation MAE - 1.9127 K - 2.07858 K 
- Validation RMSE - 2.4264 K - 2.60358 K 

The previous experiment achieved better results across all four evaluation metrics.

Therefore, although the improved sampler provided a more balanced distribution across the six boundary faces, it did not improve the inverse PINN's measured performance in this run.

## 7. Testing and Validation

Six new automated tests were added in `tests/test_collocation_lhs_improved.py`.

The tests verify:

1. Correct tensor shapes for all collocation point categories.
2. All generated coordinates remain within the normalized domain.
3. Initial points have a time coordinate equal to zero.
4. All six boundary faces are represented.
5. Boundary points are distributed evenly across the faces.
6. Sampling produces reproducible results for the same random seed.

Test results:

- Improved sampler tests: 6 passed.
- Complete project test suite: 36 passed.
- Warnings: 3 dependency deprecation warnings.
- Test failures: 0.

## 8. Conclusion

The improved boundary sampling implementation successfully generated balanced boundary collocation points across all six faces of the normalized three-dimensional domain.

The experiment demonstrated that improved geometric balance does not automatically result in better inverse PINN performance.

The previous LHS + Adam + L-BFGS configuration remains the best-performing experiment based on the current synthetic benchmark results.

The improved sampler and its training script are retained as a separate experiment for future comparison.

**Next step:** Further investigate sampling strategies and training stability using controlled experiments and multiple random seeds before selecting a final configuration.