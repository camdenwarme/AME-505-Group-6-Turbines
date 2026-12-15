function lm=cached_mixing_profile(varargin)
% Exact memoization of a geometry/parameter-only field, not a new closure.
% Compare ALL inputs, including coordinates; retain only the latest case.
persistent inputCache fieldCache
if ~isempty(inputCache) && isequaln(inputCache,varargin)
    lm=fieldCache;return
end
lm=ConstructLmu(varargin{:});
inputCache=varargin;fieldCache=lm;
end
