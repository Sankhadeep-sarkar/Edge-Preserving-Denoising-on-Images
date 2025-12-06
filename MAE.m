clc; clear; close all;

% Read and Convert Image to Grayscale
I = imread("abstract-monotone-memphis.tiff");
I = rgb2gray(I);

% Initialize Noise Factor
n_factor = 0.02;

% Image Dimensions
[rows, columns] = size(I);

% Set Number of Image Bands for Adaptive Processing
numBandsVertically = 12;  % Increased for finer filtering
numBandsHorizontally = 12;

% Compute Grid Positions
topRows = round(linspace(1, rows+1, numBandsVertically + 1));
leftColumns = round(linspace(1, columns+1, numBandsHorizontally + 1));

for i = 1:2
    noise_psnr = [];
    noise_ssim = [];
    ifthen_psnr = [];
    ifthen_ssim = [];
    
    threshold = 0.2;  % Initial threshold

    for j = 1:20
        % Add Noise to the Image
        Gn = imnoise(I, "gaussian", n_factor);
        G = Gn; % Start with noisy image
        
        % Adaptive Filtering in Segments
        for row = 1 : length(topRows) - 1
            row1 = topRows(row);
            row2 = topRows(row + 1) - 1;
            for col = 1 : length(leftColumns) - 1
                col1 = leftColumns(col);
                col2 = leftColumns(col + 1) - 1;

                subImage = Gn(row1 : row2, col1 : col2);

                % Compute Mean and Standard Deviation
                meanGray = mean(subImage(:));
                stdGray = std(double(subImage(:)));

                % Adaptive Thresholding
                adaptiveThreshold = meanGray + 0.5 * stdGray;

                % Replace Outlier Pixels with Median Filtered Values
                mask = abs(subImage - meanGray) >= adaptiveThreshold;
                filteredSubImage = medfilt2(subImage, [3, 3]); % Apply Median Filter
                subImage(mask) = filteredSubImage(mask); 

                % Store Processed Sub-Image
                G(row1:row2, col1:col2) = subImage;
            end
        end
        
        % Compute PSNR and SSIM Metrics
        noise_psnr(j) = psnr(Gn, I);
        noise_ssim(j) = ssim(Gn, I);
        ifthen_psnr(j) = psnr(G, I);
        ifthen_ssim(j) = ssim(G, I);

        % Increase Threshold for Next Iteration
        threshold = threshold + 0.2;
    end
    
    % Visualization of Results
    figure;
    sgtitle(sprintf('Iteration %d - Noise Factor %.3f', i, n_factor), 'FontSize', 16, 'FontWeight', 'bold');

    % Subplot for Noise SSIM and PSNR
    subplot(1, 2, 1);
    yyaxis left;
    plot(1:20, noise_ssim, '-bo', 'LineWidth', 2, 'MarkerSize', 6, 'MarkerFaceColor', 'b');
    ylabel('SSIM', 'FontSize', 12, 'FontWeight', 'bold');

    yyaxis right;
    plot(1:20, noise_psnr, '-rs', 'LineWidth', 2, 'MarkerSize', 6, 'MarkerFaceColor', 'r');
    ylabel('PSNR', 'FontSize', 12, 'FontWeight', 'bold');

    xlabel('Iteration', 'FontSize', 12, 'FontWeight', 'bold');
    title('Noise SSIM & PSNR', 'FontSize', 14, 'FontWeight', 'bold');
    legend({'SSIM', 'PSNR'}, 'FontSize', 10, 'Location', 'best');
    grid on;

    % Subplot for If-Then SSIM and PSNR
    subplot(1, 2, 2);
    yyaxis left;
    plot(1:20, ifthen_ssim, '-bo', 'LineWidth', 2, 'MarkerSize', 6, 'MarkerFaceColor', 'b');
    ylabel('SSIM', 'FontSize', 12, 'FontWeight', 'bold');

    yyaxis right;
    plot(1:20, ifthen_psnr, '-rs', 'LineWidth', 2, 'MarkerSize', 6, 'MarkerFaceColor', 'r');
    ylabel('PSNR', 'FontSize', 12, 'FontWeight', 'bold');

    xlabel('Iteration', 'FontSize', 12, 'FontWeight', 'bold');
    title('Filtered SSIM & PSNR', 'FontSize', 14, 'FontWeight', 'bold');
    legend({'SSIM', 'PSNR'}, 'FontSize', 10, 'Location', 'best');
    grid on;

    % Increase Noise Factor for Next Iteration
    n_factor = n_factor + 0.01;
end
