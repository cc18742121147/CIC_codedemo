function [Y,iter] = CIC(X, ind_folds, lambda2, lambda3,lambda4,option)

tol = 1e-4;
max_iter = 100;
miu = 0.1;
rho = 1.1;
num_view = length(X);
total_samples = size(ind_folds, 1);

k_idx = cell(num_view, 1);
m_idx = cell(num_view, 1);

for iv = 1:num_view
    k_idx{iv} = find(ind_folds(:,iv) ~= 0);
    m_idx{iv} = find(ind_folds(:,iv) == 0);
end


Z = option.Z_ini;
W = Z;
F = option.F_ini;
k=size(F{1},2);
GF= option.GF;
Y = zeros(total_samples, k);
R = cell(num_view, 1);
G = cell(num_view, 1);
E = cell(num_view, 1);
Q = cell(num_view, 1);
H = F;
stopC = cell(num_view,1);
l = ones(num_view, 1);

for i = 1:num_view
    G{i}=zeros(total_samples, k);
    Q{i} = solveQ(total_samples,m_idx{i});
    [RU,RS,RV]=svd(F{i}'*GF(k_idx{i},:),'econ');
    R{i}=RU(:,1:k)*RV(:,1:k)';
    G{i}(k_idx{i},:) = F{i}*R{i};
    G{i}(m_idx{i},:) =GF(m_idx{i},:);
    P{i} = solveP(total_samples,k_idx{i});
    E{i} = zeros(total_samples, k);
end

for iv = 1:num_view
    C1{iv} = zeros(size(X{iv}));
    C2{iv} = zeros(size(Z{iv}));
    C3{iv} = zeros(size(G{iv}));
    C4{iv} = zeros(size(E{iv}));
    C5{iv} = zeros(size(F{iv}));


    GB{iv} = zeros(size(G{iv}));
    CB3{iv} = zeros(size(C3{iv}));
    GA{iv} = G{iv}(k_idx{iv}, :);
    GB{iv}(m_idx{iv},:) = G{iv}(m_idx{iv}, :);
    CA3{iv} = C3{iv}(k_idx{iv}, :);
    CB3{iv}(m_idx{iv},:) = C3{iv}(m_idx{iv}, :);
end

for iter = 1:max_iter
    % ------------ Z{i} --------------
    for iv = 1:num_view
        N1 = X{iv} + C1{iv}/miu;
        Nbu= W{iv}-C2{iv}/miu;
        Z{iv} = inv(2*lambda4(iv)*eye(size(X{iv},2)) + miu*(X{iv}'*X{iv}+eye(size(X{iv},2)))) *(miu*(X{iv}' * N1+Nbu));
        % Z{iv} = inv(2*eye(size(X{iv},2)) + miu*(X{iv}'*X{iv}+eye(size(X{iv},2)))) *(miu*(X{iv}' * N1+Nbu));
    end

    % ------------ W{i} --------------
    for iv = 1:num_view
        % W{iv} = solveW(Z{iv}, H{iv}, C2{iv},lambda1,miu);
        W{iv} = solveW(Z{iv}, H{iv},C2{iv},miu);
    end

    % ------------ H{i} ---------------
    for iv = 1:num_view
        WW = (abs(W{iv}) + abs(W{iv}')) * 0.5;
        LL = diag(sum(WW)) - WW;
        N7 = F{iv} - C5{iv}/miu;
        H{iv} = inv(2*LL + miu*eye(size(LL))) *(miu*N7);
    end


    % ------------ F{i} --------------

    for iv = 1:num_view
        N2 = GA{iv} + CA3{iv}/miu;
        N8 = H{iv} +C5{iv}/miu;
        A_F = [N2 , N8];
        B_F = [R{iv} , eye(k)];
        M = A_F * B_F';
        [U, tttemp, V] = svd(M , 'econ');
        F{iv} = U(:,1:k)*(V(:,1:k))';
    end

 % ------------ Y --------------
    Y_temp = zeros(size(Y)); 
    weight_sum = zeros(size(Y));
    for iv = 1:num_view
        N5 = GB{iv} + CB3{iv}/miu;
        N6 = G{iv} - E{iv} + C4{iv}/miu;
        Mtemp = zeros(size(Y));
        Mtemp(m_idx{iv},:) = 1;
        Y_temp = Y_temp + Mtemp.*N5 +N6;
        weight_sum = weight_sum + Mtemp;
    end
    nv = num_view;
    fenmucishu = weight_sum + nv;
    Y = Y_temp./fenmucishu;
    [tttemp, y_idx] = max(Y, [], 2);
    Y = full(sparse(1:total_samples, y_idx, ones(total_samples, 1), total_samples, k)); %½«Ï¡Êè¾ØÕó×ª»¯ÎªÂú´¢´æ¾ØÕó


    % ------------ E{i} --------------
    for iv = 1:num_view
        temp = G{iv} - Y + C4{iv} / miu;
        E{iv} = solve_l1l2(temp, lambda2/(l(iv)*miu));
    end


    % ------------ G{i} --------------
    for iv = 1:num_view
        U = zeros(total_samples);
        N3 = P{iv}*F{iv}*R{iv} + Q{iv}*Y - C3{iv}/miu;
        N4 = Y + E{iv} - C4{iv}/miu;
        for j = 1: num_view
            if j == iv
                U = U;
            end
            U = U + G{j}*G{j}';
        end
        U = max(U,U');
        S = -2*lambda3*U;
        G{iv} = inv(S+2*miu*eye(size(G{j},1)))*(miu*(N3+N4));
        GA{iv} = G{iv}(k_idx{iv}, :);
        GB{iv}(m_idx{iv},:) = G{iv}(m_idx{iv}, :);
    end

    % ------------ R{i} --------------
    for iv = 1:num_view
        N2 = GA{iv} + CA3{iv}/miu;
        [tmp_u, tttemp, tmp_v] = svd(N2' * F{iv});
        R{iv} = tmp_v(:,1:k) * (tmp_u(:,1:k))';
    end

    % ------------ l{i} -------------
    for iv = 1:num_view
        E{iv} = G{iv} - Y ;
        O(iv) = sum(sqrt(sum(E{iv}.^2, 2)))+eps;
    end
    l = sqrt(O)/sum(sqrt(O));

    for iv = 1:num_view
        leq1 = X{iv}-X{iv}*Z{iv};
        leq2 = Z{iv}-W{iv};
        leq3 = G{iv}-P{iv}*F{iv}*R{iv}-Q{iv}*Y;
        leq4 = G{iv}-Y-E{iv};
        leq5 = H{iv} - F{iv};
        C1{iv} = C1{iv} + miu*leq1;
        C2{iv} = C2{iv} + miu*leq2;
        C3{iv} = C3{iv} + miu*leq3;
        C4{iv} = C4{iv} + miu*leq4;
        C5{iv} = C5{iv} + miu*leq5;
        CA3{iv} = C3{iv}(k_idx{iv}, :);
        CB3{iv}(m_idx{iv},:) = C3{iv}(m_idx{iv}, :);
    end

    stopC{iv} = max([max(max(abs(leq1))),max(max(abs(leq2))),max(max(abs(leq3))),max(max(abs(leq4))),max(max(abs(leq5)))]);
    maxstopC = max(stopC{iv});

    if maxstopC<tol 
        break;
    else
    end

    miu = min(miu * rho, 1e10);
    if maxstopC<tol
        break;
    else
    end
end
end


function [E] = solve_l1l2(E, lambda)
n = size(E, 1);
for i = 1:n
    E(i,:) = solve_l2(E(i,:), lambda);
end
end

function [x] = solve_l2(w, lambda)
nw = norm(w);
if nw > lambda
    x = (nw - lambda) * w / nw;
else
    x = zeros(length(w), 1);
end
end


function Q_i = solveQ(total_samples,missing_idx)
n_missing = length(missing_idx);
Q_i = zeros(total_samples);
for j = 1:n_missing
    Q_i(missing_idx(j), missing_idx(j)) = 1;
end
end


function P_i = solveP(total_samples, known_idx)
n_known = length(known_idx);
P_i = zeros(total_samples, n_known);
for j = 1:n_known
    P_i(known_idx(j) , j) = 1;
end
end











