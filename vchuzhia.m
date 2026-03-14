function [Sv,F]=vchuzhia(X,lamdaa,lamdac,k)
% V = length(X);
% n = size(X{1}, 2);
% for v = 1:V
% temp1 = lamdaa(v) * X{v}'* X{v};
% temp3 =  lamdac(v) * eye(n);
% Sv{v} = inv(temp1 + temp3)*(temp1 );
% W = abs(Sv{v})+abs(Sv{v})';
% L = diag(sum(W))-W;
% [U,S,V] = svd(L);
% F{v}= U(:,end-k+1:end);
% 
% end

n = size(X, 2);

temp1 = lamdaa * X'* X;
temp3 =  lamdac * eye(n);
Sv = inv(temp1 + temp3)*(temp1 );
W = abs(Sv)+abs(Sv)';
L = diag(sum(W))-W;
[U,Stemp,V] = svd(L);
F= U(:,end-k+1:end);
