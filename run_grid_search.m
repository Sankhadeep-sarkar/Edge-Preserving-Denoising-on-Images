clc; clear; close all;

I = imread("cameraman.tiff");

% Parameters to test
band_options = [6, 9, 12];
threshold_scales = [0.4, 0.6, 0.8];
initial_n_factors = [0.003, 0.005];
bilateral_smoothings = [10, 25];
gaussian_sigmas = [0.5, 1];

% Prepare to store results
results = [];
test_num = 1;
total_tests = length(band_options)^2 * length(threshold_scales) * ...
              length(initial_n_factors) * length(bilateral_smoothings) * length(gaussian_sigmas);

for bV = band_options
    for bH = band_options
        for n0 = initial_n_factors
            for scale = threshold_scales
                for bSmooth = bilateral_smoothings
                    for gSigma = gaussian_sigmas
                        fprintf('Testing %d of %d...\n', test_num, total_tests);
                        [psnr_val, ssim_val] = testDenoising(I, n0, bV, bH, scale, bSmooth, gSigma);

                        results(end+1, :) = [bV, bH, n0, scale, bSmooth, gSigma, psnr_val, ssim_val];
                        test_num = test_num + 1;
                    end
                end
            end
        end
    end
end

% Convert results to table for easier plotting
T = array2table(results, ...
    'VariableNames', {'BandsV', 'BandsH', 'NoiseStart', 'ThreshScale', 'Bilateral', 'GaussSigma', 'PSNR', 'SSIM'});

% Save table (optional)
writetable(T, 'denoising_results.csv');

% Find best result
[~, best_idx] = max(T.SSIM);
best_row = T(best_idx, :);
disp('Best configuration:');
disp(best_row);

% --- PLOTS ---

figure;
subplot(2, 1, 1);
scatter3(T.BandsV .* T.BandsH, T.ThreshScale, T.SSIM, 60, T.SSIM, 'filled');
xlabel('Total Bands (V × H)');
ylabel('Threshold Scale');
zlabel('SSIM');
title('SSIM vs Bands and Threshold');
grid on;

subplot(2, 1, 2);
scatter3(T.BandsV .* T.BandsH, T.ThreshScale, T.PSNR, 60, T.PSNR, 'filled');
xlabel('Total Bands (V × H)');
ylabel('Threshold Scale');
zlabel('PSNR');
title('PSNR vs Bands and Threshold');
grid on;

% 2D Line Plot: SSIM vs. Threshold Scale
figure;
hold on;
colors = lines(length(unique(T.BandsV)));
for i = 1:length(band_options)
    subset = T(T.BandsV == band_options(i) & T.BandsH == band_options(i), :);
    avg_ssim = grpstats(subset.SSIM, subset.ThreshScale, 'mean');
    plot(threshold_scales, avg_ssim, '-o', 'DisplayName', sprintf('Bands %d×%d', band_options(i), band_options(i)), ...
        'Color', colors(i,:));
end
xlabel('Threshold Scale');
ylabel('Average SSIM');
title('SSIM vs. Threshold Scale for Different Band Sizes');
legend show;
grid on;
