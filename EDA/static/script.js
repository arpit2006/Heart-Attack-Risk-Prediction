document.addEventListener("DOMContentLoaded", () => {
    // Global Chart Configuration for a clean, professional look
    Chart.defaults.font.family = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
    Chart.defaults.color = '#6b7280';
    
    // Tooltip styling
    Chart.defaults.plugins.tooltip.backgroundColor = '#111827';
    Chart.defaults.plugins.tooltip.titleColor = '#ffffff';
    Chart.defaults.plugins.tooltip.bodyColor = '#e5e7eb';
    Chart.defaults.plugins.tooltip.padding = 10;
    Chart.defaults.plugins.tooltip.cornerRadius = 4;
    Chart.defaults.plugins.tooltip.displayColors = false;

    const commonOptions = {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
            legend: {
                display: false
            }
        },
        scales: {
            x: {
                grid: {
                    color: '#f3f4f6',
                    drawBorder: false
                },
                ticks: {
                    font: { size: 11 }
                }
            },
            y: {
                grid: {
                    color: '#f3f4f6',
                    drawBorder: false
                },
                ticks: {
                    font: { size: 11 }
                },
                beginAtZero: true
            }
        }
    };
    
    // For horizontal bar charts, indexAxis is critical and goes in the main options object
    const horizontalOptions = {
        responsive: true,
        maintainAspectRatio: false,
        indexAxis: 'y',
        plugins: {
            legend: { display: false }
        },
        scales: {
            x: {
                beginAtZero: true,
                grid: { color: '#f3f4f6', drawBorder: false },
                ticks: { font: { size: 11 } }
            },
            y: {
                grid: { display: false },
                ticks: { font: { size: 11 } }
            }
        }
    };

    const colors = {
        primary: '#2563eb',     // Blue
        secondary: '#0ea5e9',   // Light blue
        success: '#10b981',     // Green
        warning: '#f59e0b',     // Orange
        danger: '#ef4444',      // Red
        indigo: '#6366f1',
        teal: '#14b8a6',
        neutral: '#94a3b8'
    };

    fetch('/api/data')
        .then(response => response.json())
        .then(data => {
            
            // 1. Age Count (Bar)
            new Chart(document.getElementById('ageCountChart'), {
                type: 'bar',
                data: {
                    labels: data.age_counts.labels,
                    datasets: [{
                        label: 'Patients',
                        data: data.age_counts.values,
                        backgroundColor: colors.primary,
                        borderRadius: 2
                    }]
                },
                options: commonOptions
            });

            // 2. Gender Count (Bar)
            new Chart(document.getElementById('genderCountChart'), {
                type: 'bar',
                data: {
                    labels: data.gender_counts.labels,
                    datasets: [{
                        label: 'Count',
                        data: data.gender_counts.values,
                        backgroundColor: [colors.secondary, colors.indigo],
                        borderRadius: 2
                    }]
                },
                options: commonOptions
            });

            // 3. Age Risk Chart (Line)
            new Chart(document.getElementById('ageRiskChart'), {
                type: 'line',
                data: {
                    labels: data.age_risk.labels,
                    datasets: [{
                        label: 'Average Risk',
                        data: data.age_risk.values,
                        borderColor: colors.danger,
                        backgroundColor: 'rgba(239, 68, 68, 0.05)',
                        borderWidth: 2,
                        tension: 0.3,
                        fill: true,
                        pointBackgroundColor: '#ffffff',
                        pointBorderColor: colors.danger,
                        pointRadius: 4,
                        pointHoverRadius: 6
                    }]
                },
                options: commonOptions
            });

            // 4. Diabetes Risk Chart (Bar)
            new Chart(document.getElementById('diabetesRiskChart'), {
                type: 'bar',
                data: {
                    labels: data.diabetes_risk.labels.map(l => l === "0" || l === "0.0" ? "No Diabetes" : "Diabetes"),
                    datasets: [{
                        label: 'Risk Level',
                        data: data.diabetes_risk.values,
                        backgroundColor: [colors.success, colors.danger],
                        borderRadius: 2
                    }]
                },
                options: commonOptions
            });

            // 5. Gender Risk Chart (Bar)
            new Chart(document.getElementById('genderRiskChart'), {
                type: 'bar',
                data: {
                    labels: data.gender_risk.labels,
                    datasets: [{
                        label: 'Risk Level',
                        data: data.gender_risk.values,
                        backgroundColor: [colors.secondary, colors.indigo],
                        borderRadius: 2
                    }]
                },
                options: commonOptions
            });

            // 6. Alcohol Consumption Distribution (Horizontal Bar)
            new Chart(document.getElementById('alcoholCountChart'), {
                type: 'bar',
                data: {
                    labels: data.alcohol_counts.labels,
                    datasets: [{
                        label: 'Patients',
                        data: data.alcohol_counts.values,
                        backgroundColor: colors.warning,
                        borderRadius: 2
                    }]
                },
                options: horizontalOptions
            });

            // 7. Alcohol Risk Chart (Horizontal Bar)
            new Chart(document.getElementById('alcoholRiskChart'), {
                type: 'bar',
                data: {
                    labels: data.alcohol_risk.labels,
                    datasets: [{
                        label: 'Risk Level',
                        data: data.alcohol_risk.values,
                        backgroundColor: [colors.danger, colors.warning, colors.success],
                        borderRadius: 2
                    }]
                },
                options: horizontalOptions
            });
        })
        .catch(error => console.error('Error fetching data:', error));
});
