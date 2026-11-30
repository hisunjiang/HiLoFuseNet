function [MAE, MSE, RMSE, NRMSE, R_pearson, R_squared] = ...
    Evaluations(Y, Y_hat)
%EVALUATIONS Calculate regression metrics for one trajectory axis.

Y = Y(:);
Y_hat = Y_hat(:);
if numel(Y) ~= numel(Y_hat) || isempty(Y)
    error('Observed and predicted vectors must have the same nonzero length.');
end
if any(~isfinite(Y)) || any(~isfinite(Y_hat))
    error('Observed and predicted vectors must be finite.');
end

residual = Y - Y_hat;
MSE = mean(residual .^ 2);
RMSE = sqrt(MSE);
MAE = mean(abs(residual));

targetRange = max(Y) - min(Y);
if targetRange <= eps
    error('NRMSE is undefined because the target range is zero.');
end
NRMSE = RMSE / targetRange;

correlationMatrix = corrcoef(Y, Y_hat);
R_pearson = correlationMatrix(1, 2);
totalSumSquares = sum((Y - mean(Y)) .^ 2);
if totalSumSquares <= eps
    error('R-squared is undefined because the target variance is zero.');
end
R_squared = 1 - sum(residual .^ 2) / totalSumSquares;
end
