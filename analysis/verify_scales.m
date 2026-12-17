function verify_scales
root = fileparts(fileparts(mfilename('fullpath')));
data = readtable(fullfile(root,'notable_ai_models(1950-2026).csv'),'TextType','string','VariableNamingRule','preserve');
folder = fullfile(root,'results','q4');
projections = readtable(fullfile(folder,'forecast.csv'),'TextType','string');
annual = readtable(fullfile(folder,'annual.csv'),'TextType','string');
fields = ["training_compute_flop","parameters"];
metrics = ["Compute","Parameters"];
for index = 1:numel(fields)
    values = data.(fields(index));
    series = nan(37,1);
    years = (1990:2026)';
    for step = 1:numel(years)
        subset = values(data.publication_year==years(step) & values>0);
        row = annual(annual.metric==metrics(index) & annual.year==years(step),:);
        assert(numel(subset)==row.n);
        if ~isempty(subset)
            series(step) = log10(median(subset));
            assert(abs(series(step)-log10(row.median))<1e-10);
        end
    end
    if index==1
        recent = years>=2015;
        coefficients = polyfit(years(recent)-2012,series(recent),1);
        prediction = polyval(coefficients,(2027:2030)'-2012);
    else
        slope = (series(end)-series(1))/(years(end)-years(1));
        prediction = series(end)+(1:4)'*slope;
    end
    target = projections(projections.scenario=="main" & projections.metric==metrics(index),:);
    assert(max(abs(prediction-log10(target.point)))<1e-10);
end
tokens = readtable(fullfile(folder,'dense_tokens.csv'),'TextType','string');
[found,loc] = ismember(tokens.model,data.model);
assert(all(found));
actual = data.training_compute_flop(loc)./(6*data.parameters(loc));
assert(max(abs(actual./tokens.processed_estimate-1))<1e-10);
fprintf('Verified 74 annual counts, all observed medians, 8 central forecasts and 11 token estimates.\n');
end
