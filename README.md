clear; clc; close all;

n = input('Enter number of points (at least 3): ');
while n < 3 || n ~= floor(n)
    n = input('Enter number of points (at least 3): ');
end

x = zeros(n,1);
y = zeros(n,1);
for i = 1:n
    x(i) = input(sprintf('x%d = ', i));
    y(i) = input(sprintf('y%d = ', i));
end

if length(unique(x)) < 2
    error('All x values are equal');
end

names = {'Linear','Quadratic','Cubic','Quartic','Exponential','Power','Logarithmic','Reciprocal'};
k = [2 3 4 5 2 2 2 2];

F = cell(1,8);
F{1} = @(c,x) c(1)*x + c(2);
F{2} = @(c,x) c(1)*x.^2 + c(2)*x + c(3);
F{3} = @(c,x) c(1)*x.^3 + c(2)*x.^2 + c(3)*x + c(4);
F{4} = @(c,x) c(1)*x.^4 + c(2)*x.^3 + c(3)*x.^2 + c(4)*x + c(5);
F{5} = @(c,x) exp(c(2)) .* exp(c(1)*x);
F{6} = @(c,x) exp(c(2)) .* x.^c(1);
F{7} = @(c,x) c(1)*log(x) + c(2);
F{8} = @(c,x) c(1)./x + c(2);

E = cell(1,8);
E{1} = @(c) sprintf('y = %.3g x %+.3g', c(1), c(2));
E{2} = @(c) sprintf('y = %.3g x^2 %+.3g x %+.3g', c(1), c(2), c(3));
E{3} = @(c) sprintf('y = %.3g x^3 %+.3g x^2 %+.3g x %+.3g', c(1), c(2), c(3), c(4));
E{4} = @(c) sprintf('y = %.3g x^4 %+.3g x^3 %+.3g x^2 %+.3g x %+.3g', c(1), c(2), c(3), c(4), c(5));
E{5} = @(c) sprintf('y = %.3g e^(%.3g x)', exp(c(2)), c(1));
E{6} = @(c) sprintf('y = %.3g x^%.3g', exp(c(2)), c(1));
E{7} = @(c) sprintf('y = %.3g ln(x) %+.3g', c(1), c(2));
E{8} = @(c) sprintf('y = %.3g/x %+.3g', c(1), c(2));

SST = sum((y - mean(y)).^2);

valid = zeros(1,8);
C = cell(1,8);
YH = zeros(n,8);
SSE = zeros(1,8);
RMSE = zeros(1,8);
R2 = zeros(1,8);
adj = -inf(1,8);
ortho = zeros(1,8);

for j = 1:8
    ok = 1;
    one = ones(n,1);

    if j == 1
        A = [x one]; t = y;
    elseif j == 2
        A = [x.^2 x one]; t = y;
    elseif j == 3
        A = [x.^3 x.^2 x one]; t = y;
    elseif j == 4
        A = [x.^4 x.^3 x.^2 x one]; t = y;
    elseif j == 5
        if all(y > 0)
            A = [x one]; t = log(y);
        else
            ok = 0;
        end
    elseif j == 6
        if all(x > 0) && all(y > 0)
            A = [log(x) one]; t = log(y);
        else
            ok = 0;
        end
    elseif j == 7
        if all(x > 0)
            A = [log(x) one]; t = y;
        else
            ok = 0;
        end
    elseif j == 8
        if all(x > 0) || all(x < 0)
            A = [1./x one]; t = y;
        else
            ok = 0;
        end
    end

    if ok == 0
        fprintf('Skipped %s: data not valid\n', names{j});
        continue
    end
    if n <= k(j)
        fprintf('Skipped %s: too few points\n', names{j});
        continue
    end
    if rank(A) < k(j)
        fprintf('Skipped %s: A columns are dependent\n', names{j});
        continue
    end

    c = (A' * A) \ (A' * t);

    yhat = F{j}(c, x);
    e = y - yhat;
    sse = e' * e;

    if SST ~= 0
        r2 = 1 - sse / SST;
    else
        r2 = 1;
    end

    valid(j) = 1;
    C{j} = c;
    YH(:,j) = yhat;
    SSE(j) = sse;
    RMSE(j) = sqrt(sse / n);
    R2(j) = r2;
    adj(j) = 1 - (1 - r2) * (n - 1) / (n - k(j));
    ortho(j) = max(abs(A' * (t - A * c)));
end

idx = find(valid);
[~, ib] = max(adj);

fprintf('\n');
fprintf('%s\n', repmat('=', 1, 90));
fprintf('%-13s%3s%12s%12s%9s%9s%14s\n', 'Model', 'k', 'SSE', 'RMSE', 'R2', 'AdjR2', 'max|A^T e|');
fprintf('%s\n', repmat('-', 1, 90));
for j = idx
    fprintf('%-13s%3d%12.4f%12.4f%9.4f%9.4f%14.2e\n', names{j}, k(j), SSE(j), RMSE(j), R2(j), adj(j), ortho(j));
end
fprintf('%s\n', repmat('=', 1, 90));

fprintf('\nEquations:\n');
for j = idx
    fprintf('  %-12s%s\n', names{j}, E{j}(C{j}));
end

fprintf('\nBest model (highest Adjusted R2): %s\n', names{ib});

xs = linspace(min(x), max(x), 300)';
m = length(idx);
cols = 4;
rows = ceil(m / cols);

figure('Name', 'Each model', 'Position', [30 50 380*cols 330*rows]);
for p = 1:m
    j = idx(p);
    subplot(rows, cols, p);
    hold on;
    scatter(x, y, 70, [0 0.3 1], 'filled', 'MarkerEdgeColor', 'k', 'LineWidth', 1);
    plot(xs, F{j}(C{j}, xs), 'r', 'LineWidth', 2);
    for i = 1:n
        plot([x(i) x(i)], [y(i) YH(i,j)], 'g--');
    end
        nm = names{j};
    clr = 'w';          
    if j == ib
        nm = [nm '  (BEST)'];
        clr = [1 0.85 0];   
    end
    title({nm, E{j}(C{j}), sprintf('R2 = %.3f  AdjR2 = %.3f', R2(j), adj(j))}, ...
        'Interpreter', 'none', 'FontSize', 8, 'Color', clr);
    xlabel('x'); ylabel('y'); grid on;
end

figure('Name', 'Comparison', 'Position', [100 100 1000 420]);

subplot(1, 2, 1);
hold on;
scatter(x, y, 80, [0 0.3 1], 'filled', 'MarkerEdgeColor', 'k', 'LineWidth', 1, 'DisplayName', 'Data');
for j = idx
    lw = 1.5;
    nm = names{j};
    if j == ib
        lw = 3.5;
        nm = [nm ' (best)'];
    end
    plot(xs, F{j}(C{j}, xs), 'LineWidth', lw, 'DisplayName', nm);
end
legend('show', 'Location', 'best');
xlabel('x'); ylabel('y'); title('All fits together'); grid on;

subplot(1, 2, 2);
b = bar(adj(idx));
b.FaceColor = 'flat';
b.CData = repmat([0 0.45 0.74], m, 1);
b.CData(find(idx == ib), :) = [0.85 0.1 0.1];
set(gca, 'XTick', 1:m, 'XTickLabel', names(idx), 'XTickLabelRotation', 30);
ylabel('Adjusted R2');
title('Model comparison (higher is better)');
grid on;

figure('Name', 'Residuals', 'Position', [60 100 380*cols 300*rows]);
for p = 1:m
    j = idx(p);
    subplot(rows, cols, p);
    hold on;
    plot([min(x) max(x)], [0 0], 'Color', [0.5 0.5 0.5]);
    stem(x, y - YH(:,j), 'r', 'filled');
    title(sprintf('Residuals: %s (RMSE = %.3f)', names{j}, RMSE(j)), 'Interpreter', 'none');
    xlabel('x'); ylabel('y - yhat'); grid on;
end
