%--------------------------------------------------------------------------
% This function takes an adjacency matrix of a graph and computes the 
% clustering of the nodes using the spectral clustering algorithm of 
% Ng, Jordan and Weiss.
% CMat: NxN adjacency matrix
% n: number of groups for clustering
% groups: N-dimensional vector containing the memberships of the N points 
% to the n groups obtained by spectral clustering
%--------------------------------------------------------------------------
% Copyright @ Ehsan Elhamifar, 2012
%--------------------------------------------------------------------------
%--------------------------------------------------------------------------
%此函数接收一个图的邻接矩阵，并使用 Ng、Jordan 和 Weiss 提出的谱聚类算法计算节点的聚类情况。
% CMat：NxN 邻接矩阵
% n：聚类的组数
% groups：一个 N 维向量，其中包含 N 个点在通过谱聚类获得的 n 个组中的归属情况。
% 版权声明 @ 埃桑·埃尔哈米法尔，2012 年
% 本文件的版权归埃桑·埃尔哈米法尔
function groups = SpectralClustering(CKSym,n)

warning off;      %静默处理已知非致命警告
N = size(CKSym,1);
MAXiter = 1000; % Maximum number of iterations for KMeans 
REPlic = 20; % Number of replications for KMeans

% Normalized spectral clustering according to Ng & Jordan & Weiss
% using Normalized Symmetric Laplacian L = I - D^{-1/2} W D^{-1/2}
DN = diag( 1./sqrt(sum(CKSym)+eps) );
LapN = speye(N) - DN * CKSym * DN;
[uN,sN,vN] = svd(LapN);
kerN = vN(:,N-n+1:N);
for i = 1:N
    kerNS(i,:) = kerN(i,:) ./ norm(kerN(i,:)+eps);
end
groups = kmeans(kerNS,n,'maxiter',MAXiter,'replicates',REPlic,'EmptyAction','singleton');