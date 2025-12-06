% Load and preprocess image
I = imread("abstract-monotone-memphis.tiff");
I = im2gray(I);       % Safe grayscale conversion
I = im2uint8(I);
I_orig = I;

% Add Gaussian noise
n_factor = 0.02;
I_noisy = imnoise(I, 'gaussian', 0, n_factor);

% Parameters
kernel_size = 3;
sigma_values = 5:5:50;   % Try sigma from 5 to 50 in steps of 5

% Preallocate results
psnr_scores = zeros(size(sigma_values));
ssim_scores = zeros(size(sigma_values));

% Loop over sigma values
for k = 1:length(sigma_values)
    sigma = sigma_values(k);
    [filtered, psnr_val, ssim_val] = sigma_filter_with_metrics(I_noisy, I_orig, kernel_size, sigma);
    
    psnr_scores(k) = psnr_val;
    ssim_scores(k) = ssim_val;
end

% Find best sigma
[~, best_psnr_idx] = max(psnr_scores);
[~, best_ssim_idx] = max(ssim_scores);

fprintf('Best PSNR: %.2f dB at sigma = %d\n', psnr_scores(best_psnr_idx), sigma_values(best_psnr_idx));
fprintf('Best SSIM: %.4f at sigma = %d\n', ssim_scores(best_ssim_idx), sigma_values(best_ssim_idx));

% Plot PSNR and SSIM vs Sigma
figure;
yyaxis left;
plot(sigma_values, psnr_scores, '-o', 'LineWidth', 2);
ylabel('PSNR (dB)');
yyaxis right;
plot(sigma_values, ssim_scores, '-s', 'LineWidth', 2);
ylabel('SSIM');

xlabel('Sigma Value');
title('Sigma Filter Performance');
legend('PSNR', 'SSIM');
grid on;

% --- Sigma Filter Function ---
function [filtered_img, psnr_val, ssim_val] = sigma_filter_with_metrics(noisy_img, original_img, kernel_size, sigma)
    noisy_img = double(noisy_img);
    original_img = double(original_img);
    
    [rows, cols] = size(noisy_img);
    pad = floor(kernel_size / 2);
    padded_img = padarray(noisy_img, [pad pad], 'symmetric');
    filtered_img = zeros(size(noisy_img));
    
    for i = 1:rows
        for j = 1:cols
            window = padded_img(i:i+2*pad, j:j+2*pad);
            center_val = padded_img(i+pad, j+pad);
            mask = abs(window - center_val) < sigma;
            selected_vals = window(mask);
            filtered_img(i, j) = mean(selected_vals);
        end
    end

    filtered_img = uint8(filtered_img);
    original_img = uint8(original_img);

    psnr_val = psnr(filtered_img, original_img);
    ssim_val = ssim(filtered_img, original_img);
end
