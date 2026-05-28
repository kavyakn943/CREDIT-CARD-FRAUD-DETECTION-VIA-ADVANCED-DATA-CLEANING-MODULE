document.addEventListener('DOMContentLoaded', () => {
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('inputRef');
    const procBtn = document.getElementById('procBtn');
    const dlBtn = document.getElementById('dlBtn');

    // Trigger click on hidden input selector
    dropzone.addEventListener('click', () => fileInput.click());

    // Intercept default browser drag-and-drop actions
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => e.preventDefault(), false);
        document.body.addEventListener(eventName, (e) => e.preventDefault(), false);
    });

    ['dragenter', 'dragover'].forEach(eventName => {
        dropzone.addEventListener(eventName, () => dropzone.classList.add('dragover'), false);
    });
    ['dragleave', 'drop'].forEach(eventName => {
        dropzone.addEventListener(eventName, () => dropzone.classList.remove('dragover'), false);
    });

    // Ingestion Handlers
    dropzone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            fileInput.files = files;
            executeDataUpload(files[0]);
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            executeDataUpload(e.target.files[0]);
        }
    });

    function executeDataUpload(file) {
        document.getElementById('uploadLabel').innerText = `Target File: ${file.name}`;
        const form = new FormData();
        form.append('file', file);
        
        fetch('/api/upload', { method: 'POST', body: form })
        .then(res => res.json())
        .then(d => {
            if(d.success) {
                // Populate Dashboard Indicators
                document.getElementById('q_before').innerText = `${d.metrics.score}%`;
                document.getElementById('raw_rows').innerText = d.metrics.rows.toLocaleString();
                document.getElementById('raw_miss').innerText = d.metrics.missing.toLocaleString();
                document.getElementById('raw_dup').innerText = d.metrics.dups.toLocaleString();
                document.getElementById('raw_max').innerText = `$${d.metrics.max_val.toLocaleString()}`;
                
                // Mount Baseline Plots
                document.getElementById('p_heat').src = `data:image/png;base64,${d.plots.heatmap}`;
                document.getElementById('p_box').src = `data:image/png;base64,${d.plots.boxplot}`;
                document.getElementById('p_dist').src = `data:image/png;base64,${d.plots.distribution}`;
                document.getElementById('p_corr').src = `data:image/png;base64,${d.plots.correlation}`;
                
                procBtn.disabled = false;
            } else { alert("Ingest parse failure: " + d.error); }
        });
    }

    // Pipeline Execution Event Listener
    procBtn.addEventListener('click', () => {
        document.getElementById('loaderRef').style.display = "block";
        procBtn.disabled = true;
        
        fetch('/api/process', { method: 'POST' })
        .then(res => res.json())
        .then(d => {
            document.getElementById('loaderRef').style.display = "none";
            if(d.success) {
                document.getElementById('q_after').innerText = `${d.metrics.score}%`;
                
                // Populate Managed Discrepancy Coordinates
                document.getElementById('clean_rows').innerText = d.metrics.rows.toLocaleString();
                document.getElementById('clean_miss').innerText = d.metrics.missing;
                document.getElementById('clean_dup').innerText = d.metrics.dups;
                document.getElementById('clean_max').innerText = `Capped ($${d.metrics.max_val.toFixed(1)})`;
                
                // Populate Strategy Matrix Benchmark Cells
                document.getElementById('m_std').innerText = d.comparison.m_std;
                document.getElementById('k_std').innerText = d.comparison.k_std;
                document.getElementById('m_auc').innerText = d.comparison.m_auc;
                document.getElementById('k_auc').innerText = d.comparison.k_auc;
                
                document.getElementById('p_comp').src = `data:image/png;base64,${d.plots.comparison}`;
                dlBtn.disabled = false;
            } else { 
                alert("Pipeline Failure: " + d.error); 
                procBtn.disabled = false; 
            }
        }).catch((err) => {
            document.getElementById('loaderRef').style.display = "none";
            procBtn.disabled = false;
            alert("Network connection drop error: " + err);
        });
    });

    // Event Listener for PDF Download
    dlBtn.addEventListener('click', () => {
        window.location.href = '/api/download_pdf';
    });
});