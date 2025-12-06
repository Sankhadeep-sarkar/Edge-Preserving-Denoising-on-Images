clc; clear; close all;

% Read and Convert Image to Grayscale
I = imread("cameraman.tiff");
% I = rgb2gray(I);

% Image Dimensions
[rows, columns] = size(I);

% Number of Segments for Adaptive Processing
numBandsVertically = 12;
numBandsHorizontally = 12;

% Compute Grid Positions
topRows = round(linspace(1, rows+1, numBandsVertically + 1));
leftColumns = round(linspace(1, columns+1, numBandsHorizontally + 1));

% Initial Noise Factor
n_factor = 0.005;

for i = 1:3
    noise_psnr = [];
    noise_ssim = [];
    ifthen_psnr = [];
    ifthen_ssim = [];
    
    for j = 1:20
        % Add Gaussian Noise
        Gn = imnoise(I, "gaussian", n_factor);
        G = Gn;  % Start with noisy image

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

                % Adaptive Threshold
                adaptiveThreshold = meanGray + 0.6 * stdGray;

                % Mask of Outlier Pixels
                mask = abs(subImage - meanGray) >= adaptiveThreshold;
                
                % Check Image Patch Size Before Applying `imbilatfilt`
                [subRows, subCols] = size(subImage);
                if subRows > 61 && subCols > 61
                    % Apply Bilateral Filter for Large Patches
                    filteredSubImage = imbilatfilt(double(subImage), 25, 15);
                else
                    % Apply Gaussian Filter for Small Patches
                    filteredSubImage = imgaussfilt(double(subImage), 1);
                end
                
                % Replace Outlier Pixels with Smoothed Pixels
                subImage(mask) = filteredSubImage(mask);

                % Additional Median Filter for Further Noise Reduction
                subImage = medfilt2(subImage, [5, 5]);

                % Store Processed Sub-Image
                G(row1:row2, col1:col2) = subImage;
            end
        end
        
        % Compute PSNR and SSIM
        noise_psnr(j) = psnr(Gn, I);
        noise_ssim(j) = ssim(Gn, I);
        ifthen_psnr(j) = psnr(G, I);
        ifthen_ssim(j) = ssim(G, I);

        % Increase Noise Factor
        n_factor = n_factor + 0.002;
    end
    
    % Plot Results
    figure;
    sgtitle(sprintf('Iteration %d - Noise Factor %.3f', i, n_factor), 'FontSize', 16, 'FontWeight', 'bold');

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

    % Gradually Increase Noise Factor
    n_factor = n_factor + 0.002;
end
