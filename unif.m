function F=unif(YYY,INI,numClust)

MAXiter=1000;

group=kmeans(YYY, numClust,'maxiter',MAXiter,'Start',YYY(INI,:),'EmptyAction','singleton');
for asdf=1:numClust
    idx=find(group==asdf);
    F(idx,asdf)=1;
end
