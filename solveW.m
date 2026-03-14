% function W = solveW(Z, F, C2, lambda1,miu)
% 
% [n, tttemp] = size(F);
% 
% P = EuDist2(F, F, 0); 
% U = Z + C2/miu;
% 
% temp = lambda1 * P / (2 * miu);
%     W = sign(U) .* max(abs(U) - temp, 0);
% end



function W = solveW(Z, F, C2,miu)

[n, tttemp] = size(F);

P = EuDist2(F, F, 0); 
U = Z + C2/miu;

temp = P / (2 * miu);
    W = sign(U) .* max(abs(U) - temp, 0);
end
