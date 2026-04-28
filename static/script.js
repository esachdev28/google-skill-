let biasChartInstance = null;

function updateBiasChart(maleRate, femaleRate) {
    const ctx = document.getElementById('biasChart').getContext('2d');
    
    if (biasChartInstance) {
        biasChartInstance.destroy();
    }

    biasChartInstance = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['Male Approval Rate', 'Female Approval Rate'],
            datasets: [{
                label: 'Approval Rate (%)',
                data: [(maleRate * 100).toFixed(1), (femaleRate * 100).toFixed(1)],
                backgroundColor: [
                    'rgba(59, 130, 246, 0.7)',
                    'rgba(167, 139, 250, 0.7)'
                ],
                borderColor: [
                    'rgb(59, 130, 246)',
                    'rgb(167, 139, 250)'
                ],
                borderWidth: 1
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    ticks: { color: '#94a3b8' }
                },
                x: {
                    ticks: { color: '#94a3b8' }
                }
            },
            plugins: {
                legend: { display: false }
            }
        }
    });
}

function displayMetrics(data) {
    document.getElementById('train-acc').textContent = (data.accuracy * 100).toFixed(1) + '%';
    document.getElementById('bias-diff').textContent = (data.bias.bias_difference * 100).toFixed(1) + '%';
    document.getElementById('bias-explanation').textContent = data.bias.explanation;
    updateBiasChart(data.bias.male_approval_rate, data.bias.female_approval_rate);
    document.getElementById('main-dashboard').classList.remove('hidden');
}

document.getElementById('train-btn').addEventListener('click', async () => {
    const btn = document.getElementById('train-btn');
    btn.textContent = 'Training...';
    
    try {
        const response = await fetch('/train', { method: 'POST' });
        const data = await response.json();
        
        document.getElementById('train-results').classList.remove('hidden');
        displayMetrics(data);
        
    } catch (e) {
        console.error(e);
        alert('Error training model');
    } finally {
        btn.textContent = 'Retrain Model';
    }
});

function getFormData() {
    return {
        gender: document.getElementById('input-gender').value,
        age: parseInt(document.getElementById('input-age').value),
        income: parseInt(document.getElementById('input-income').value),
        loan_amount: parseInt(document.getElementById('input-loan').value),
        credit_score: parseInt(document.getElementById('input-credit').value),
        employment_status: document.getElementById('input-emp').value
    };
}

document.getElementById('predict-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    
    const formData = getFormData();
    
    const response = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(formData)
    });
    
    const data = await response.json();
    
    document.getElementById('prediction-result').classList.remove('hidden');
    document.getElementById('pred-outcome').textContent = data.prediction;
    document.getElementById('pred-outcome').style.color = data.prediction === 'Approved' ? 'var(--success)' : 'var(--danger)';
    document.getElementById('pred-prob').textContent = (data.probability * 100).toFixed(1) + '%';
    
    const warningEl = document.getElementById('pred-warning');
    if (data.warning) {
        warningEl.textContent = data.warning;
        warningEl.classList.remove('hidden');
    } else {
        warningEl.classList.add('hidden');
    }
});

document.getElementById('counterfactual-btn').addEventListener('click', async () => {
    const formData = getFormData();
    
    const response = await fetch('/counterfactual', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(formData)
    });
    
    const data = await response.json();
    
    if (data.error && !data.original) {
        alert(data.error);
        return;
    }
    
    document.getElementById('counterfactual-result').classList.remove('hidden');
    document.getElementById('cf-orig-gender').textContent = formData.gender;
    document.getElementById('cf-orig-pred').textContent = data.original.prediction;
    
    document.getElementById('cf-flip-gender').textContent = data.flipped_gender;
    document.getElementById('cf-flip-pred').textContent = data.flipped.prediction;
    
    const warningEl = document.getElementById('cf-warning');
    warningEl.textContent = data.message;
    warningEl.classList.remove('hidden');
    if (data.changed) {
        warningEl.style.borderColor = 'var(--danger)';
        warningEl.style.color = 'var(--danger)';
        warningEl.style.background = 'rgba(239, 68, 68, 0.1)';
    } else {
        warningEl.style.borderColor = 'var(--success)';
        warningEl.style.color = 'var(--success)';
        warningEl.style.background = 'rgba(16, 185, 129, 0.1)';
    }
});

async function applyFix(method) {
    try {
        const response = await fetch('/fix-bias', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ method })
        });
        
        const data = await response.json();
        displayMetrics(data);
        
        // Fetch comparison
        const compRes = await fetch('/compare');
        const compData = await compRes.json();
        
        document.getElementById('compare-section').classList.remove('hidden');
        document.getElementById('comp-before-acc').textContent = (compData.before.accuracy * 100).toFixed(1) + '%';
        document.getElementById('comp-before-bias').textContent = (compData.before.bias.bias_difference * 100).toFixed(1) + '%';
        
        document.getElementById('comp-after-acc').textContent = (compData.after.accuracy * 100).toFixed(1) + '%';
        document.getElementById('comp-after-bias').textContent = (compData.after.bias.bias_difference * 100).toFixed(1) + '%';
        
        alert(`Bias fix applied using ${method === 'remove_gender' ? 'Gender Removal' : 'Dataset Rebalancing'}! Check Comparison Section.`);
        
    } catch(e) {
        console.error(e);
        alert('Error applying fix');
    }
}

document.getElementById('fix-remove-btn').addEventListener('click', () => applyFix('remove_gender'));
document.getElementById('fix-rebalance-btn').addEventListener('click', () => applyFix('rebalance'));
