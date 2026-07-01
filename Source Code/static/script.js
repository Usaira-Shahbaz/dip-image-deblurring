document.addEventListener('DOMContentLoaded', () => {

    // -----------------------------------------------------------------------
    // DOM References
    // -----------------------------------------------------------------------
    const uploadZone              = document.getElementById('upload-zone');
    const fileInput               = document.getElementById('file-input');
    const uploadPreviewContainer  = document.getElementById('upload-preview-container');
    const uploadPreview           = document.getElementById('upload-preview');
    const btnRemoveUpload         = document.getElementById('btn-remove-upload');

    const useGridsCheckbox        = document.getElementById('use-grids');
    const modelSizeSelect         = document.getElementById('model-size');
    const tileSizeGroup           = document.getElementById('tile-size-group');
    const tileSizeSelect          = document.getElementById('tile-size');
    const btnProcess              = document.getElementById('btn-process');
    const btnProcessLabel         = document.getElementById('btn-process-label');
    const testGallery             = document.getElementById('test-gallery');

    const stateEmpty              = document.getElementById('state-empty');
    const stateProcessing         = document.getElementById('state-processing');
    const stateResult             = document.getElementById('state-result');

    const hardwareBadge           = document.getElementById('hardware-badge');
    const btnDownload             = document.getElementById('btn-download');

    const logLoad                 = document.getElementById('log-load');
    const logInference            = document.getElementById('log-inference');
    const logSave                 = document.getElementById('log-save');

    const modeSlider              = document.getElementById('mode-slider');
    const modeSide                = document.getElementById('mode-side');
    const sliderViewer            = document.getElementById('slider-viewer');
    const sideViewer              = document.getElementById('side-viewer');

    const imgBefore               = document.getElementById('img-before');
    const imgAfter                = document.getElementById('img-after');
    const imgBeforeSide           = document.getElementById('img-before-side');
    const imgAfterSide            = document.getElementById('img-after-side');

    const processingModelLabel    = document.getElementById('processing-model-label');
    const resultModelTag          = document.getElementById('result-model-tag');

    const modelInfoName           = document.getElementById('model-info-name');
    const modelInfoStatus         = document.getElementById('model-info-status');

    // -----------------------------------------------------------------------
    // App State
    // -----------------------------------------------------------------------
    let selectedFile       = null;
    let selectedTestImage  = null;
    let sliderInitialized  = false;
    let resizeObserver     = null;

    // -----------------------------------------------------------------------
    // 1. FETCH MODEL STATUS
    // -----------------------------------------------------------------------
    async function fetchModelStatus() {
        try {
            const res = await fetch('/api/status');
            const status = await res.json();
            
            const w64 = status.models["64"];
            const w32 = status.models["32"];
            
            // Highlight if at least one model is available
            if (w64.available || w32.available) {
                modelInfoName.textContent = "NAFNet GoPro";
                modelInfoStatus.className = 'model-info-status loaded';
                modelInfoStatus.innerHTML = `<i class="fa-solid fa-circle-check"></i> Ready`;
                
                hardwareBadge.textContent = status.is_gpu ? `GPU: ${status.device}` : 'CPU Acceleration';
                if (status.is_gpu) {
                    hardwareBadge.parentElement.classList.add('glow-green');
                } else {
                    hardwareBadge.parentElement.classList.remove('glow-green');
                }
                
                // Disable option if a model is unavailable
                if (!w64.available) modelSizeSelect.options[0].disabled = true;
                if (!w32.available) modelSizeSelect.options[1].disabled = true;
                
                // Set default to 32 if 64 is missing
                if (!w64.available && w32.available) modelSizeSelect.value = "32";
                
            } else {
                modelInfoName.textContent = 'Models Not Found';
                modelInfoStatus.className = 'model-info-status unavailable';
                modelInfoStatus.innerHTML = `<i class="fa-solid fa-circle-xmark"></i> Missing`;
                hardwareBadge.textContent = 'Unknown Device';
            }
        } catch (e) {
            console.error('Could not fetch model status', e);
        }
    }

    // -----------------------------------------------------------------------
    // 2. UI STATE MANAGEMENT
    // -----------------------------------------------------------------------
    function showState(state) {
        stateEmpty.classList.add('hidden');
        stateProcessing.classList.add('hidden');
        stateResult.classList.add('hidden');

        if (state === 'empty')        stateEmpty.classList.remove('hidden');
        if (state === 'processing')   stateProcessing.classList.remove('hidden');
        if (state === 'result')       stateResult.classList.remove('hidden');
    }

    // -----------------------------------------------------------------------
    // 3. TILED INFERENCE TOGGLE
    // -----------------------------------------------------------------------
    useGridsCheckbox.addEventListener('change', () => {
        tileSizeGroup.classList.toggle('hidden', !useGridsCheckbox.checked);
    });

    // -----------------------------------------------------------------------
    // 4. UPLOAD & DRAG-DROP
    // -----------------------------------------------------------------------
    uploadZone.addEventListener('click', (e) => {
        if (e.target === fileInput) return;
        if (e.target === btnRemoveUpload || btnRemoveUpload.contains(e.target)) return;
        if (!selectedFile && !selectedTestImage) fileInput.click();
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files[0]) handleFileSelection(e.target.files[0]);
    });

    ['dragenter', 'dragover'].forEach(ev => {
        uploadZone.addEventListener(ev, (e) => {
            e.preventDefault(); e.stopPropagation();
            uploadZone.classList.add('dragover');
        }, false);
    });

    ['dragleave', 'drop'].forEach(ev => {
        uploadZone.addEventListener(ev, (e) => {
            e.preventDefault(); e.stopPropagation();
            uploadZone.classList.remove('dragover');
        }, false);
    });

    uploadZone.addEventListener('drop', (e) => {
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            handleFileSelection(e.dataTransfer.files[0]);
        }
    });

    function handleFileSelection(file) {
        if (!file.type.match('image.*')) { alert('Please select a valid image file.'); return; }
        selectedFile      = file;
        selectedTestImage = null;

        document.querySelectorAll('.gallery-item').forEach(i => i.classList.remove('active'));

        const reader = new FileReader();
        reader.onload = (e) => {
            uploadPreview.src = e.target.result;
            uploadPreviewContainer.classList.remove('hidden');
            enableProcessButton();
        };
        reader.readAsDataURL(file);
    }

    btnRemoveUpload.addEventListener('click', (e) => {
        e.preventDefault(); e.stopPropagation();
        clearSelection();
    });

    function clearSelection() {
        selectedFile      = null;
        selectedTestImage = null;
        fileInput.value   = '';
        uploadPreview.src = '#';
        uploadPreviewContainer.classList.add('hidden');
        disableProcessButton();
        document.querySelectorAll('.gallery-item').forEach(i => i.classList.remove('active'));
    }

    function enableProcessButton()  { btnProcess.classList.remove('disabled'); btnProcess.removeAttribute('disabled'); }
    function disableProcessButton() { btnProcess.classList.add('disabled'); btnProcess.setAttribute('disabled', 'true'); }

    // -----------------------------------------------------------------------
    // 5. DEMO GALLERY
    // -----------------------------------------------------------------------
    async function loadTestImages() {
        // Feature removed
    }

    function selectTestImage(element, imgName) {
        selectedFile      = null;
        selectedTestImage = imgName;

        document.querySelectorAll('.gallery-item').forEach(i => i.classList.remove('active'));
        element.classList.add('active');

        uploadPreview.src = `/test_images/${imgName}`;
        uploadPreviewContainer.classList.remove('hidden');
        enableProcessButton();
    }

    loadTestImages();

    // -----------------------------------------------------------------------
    // 6. PROCESS BUTTON → INFERENCE
    // -----------------------------------------------------------------------
    btnProcess.addEventListener('click', async () => {
        if (!selectedFile && !selectedTestImage) return;

        showState('processing');
        resetProcessingLogs();

        const formData = new FormData();
        if (selectedFile)      formData.append('image',      selectedFile);
        else if (selectedTestImage) formData.append('test_image', selectedTestImage);
        formData.append('use_grids', useGridsCheckbox.checked);
        formData.append('tile_size', tileSizeSelect.value);
        formData.append('model_size', modelSizeSelect.value);

        const logAnimation = animateLogs();

        try {
            const res  = await fetch('/api/deblur', { method: 'POST', body: formData });
            const data = await res.json();
            clearInterval(logAnimation);

            if (data.success) {
                setLogSuccess(logLoad,      'Tensors generated successfully');
                setLogSuccess(logInference, 'NAFNet model inference complete');
                setLogSuccess(logSave,      'Restored outputs created');

                setTimeout(() => displayResults(data), 400);
            } else {
                showErrorState(data.error || 'Deblurring failed.');
            }
        } catch (err) {
            clearInterval(logAnimation);
            showErrorState('Network or server error occurred.');
        }
    });

    function resetProcessingLogs() {
        logLoad.className      = 'log-item active';
        logLoad.innerHTML      = '<i class="fa-solid fa-circle-notch fa-spin"></i> Preparing tensors...';
        logInference.className = 'log-item';
        logInference.innerHTML = '<i class="fa-regular fa-circle"></i> Running model forward pass...';
        logSave.className      = 'log-item';
        logSave.innerHTML      = '<i class="fa-regular fa-circle"></i> Generating deblurred outputs...';
    }

    function setLogSuccess(el, text) {
        el.className = 'log-item success';
        el.innerHTML = `<i class="fa-solid fa-circle-check"></i> ${text}`;
    }

    function animateLogs() {
        let elapsed = 0;
        return setInterval(() => {
            elapsed += 100;
            if (elapsed === 800) {
                setLogSuccess(logLoad, 'Tensors generated successfully');
                logInference.className = 'log-item active';
                logInference.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i> Running model forward pass...';
            } else if (elapsed === 2200) {
                setLogSuccess(logInference, 'NAFNet model inference complete');
                logSave.className = 'log-item active';
                logSave.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i> Reconstructing high-resolution details...';
            }
        }, 100);
    }

    function showErrorState(msg) {
        showState('empty');
        alert(`Error: ${msg}`);
    }

    // -----------------------------------------------------------------------
    // 7. DISPLAY RESULTS
    // -----------------------------------------------------------------------
    function displayResults(data) {
        const t   = new Date().getTime();
        const inp = `${data.input_url}?t=${t}`;
        const out = `${data.output_url}?t=${t}`;

        imgBefore.src     = inp;
        imgAfter.src      = out;
        imgBeforeSide.src = inp;
        imgAfterSide.src  = out;

        btnDownload.href     = out;
        btnDownload.download = `deblurred_${data.stats.width}x${data.stats.height}.png`;

        // Stats
        document.getElementById('stat-time').textContent       = `${data.stats.inference_time}s`;
        document.getElementById('stat-device').textContent     = data.stats.device;
        document.getElementById('stat-resolution').textContent = `${data.stats.width} × ${data.stats.height}`;
        document.getElementById('stat-throughput').textContent = `${data.stats.speed_mp_s} MP/s`;
        document.getElementById('stat-model').textContent      = data.stats.model_display || 'NAFNet';

        const comp    = Math.round(((data.stats.out_size_kb - data.stats.orig_size_kb) / data.stats.orig_size_kb) * 100);
        const compSign = comp >= 0 ? '+' : '';
        document.getElementById('stat-filesize').innerHTML =
            `${data.stats.out_size_kb} KB <span class="badge" style="margin-left:5px;background:rgba(255,255,255,0.05);color:var(--text-muted);font-size:9px">${compSign}${comp}%</span>`;

        // Result model tag
        resultModelTag.innerHTML = `<i class="fa-solid fa-camera-rotate"></i> <span>${data.stats.model_display || 'NAFNet GoPro'}</span>`;

        showState('result');

        imgAfter.onload = () => initSplitSlider();
    }

    // -----------------------------------------------------------------------
    // 8. SPLIT SLIDER
    // -----------------------------------------------------------------------
    function initSplitSlider() {
        const container    = document.getElementById('split-container');
        const beforeWrapper = document.getElementById('before-wrapper');
        const handle       = document.getElementById('split-handle');
        if (!container || !beforeWrapper || !handle) return;

        let active = false;

        beforeWrapper.style.width = '50%';
        handle.style.left         = '50%';

        function moveSlider(x) {
            const rect = container.getBoundingClientRect();
            let pos    = ((x - rect.left) / rect.width) * 100;
            pos        = Math.max(0, Math.min(100, pos));
            beforeWrapper.style.width = `${pos}%`;
            handle.style.left         = `${pos}%`;
        }

        function adjustOverlay() {
            const rect = imgAfter.getBoundingClientRect();
            imgBefore.style.width  = `${rect.width}px`;
            imgBefore.style.height = `${rect.height}px`;
        }

        if (resizeObserver) resizeObserver.disconnect();
        resizeObserver = new ResizeObserver(adjustOverlay);
        resizeObserver.observe(imgAfter);
        adjustOverlay();

        if (sliderInitialized) return;
        sliderInitialized = true;

        handle.addEventListener('mousedown', () => { active = true; });
        window.addEventListener('mouseup',   () => { active = false; });
        window.addEventListener('mousemove', (e) => { if (active) moveSlider(e.pageX); });

        handle.addEventListener('touchstart', () => { active = true; });
        window.addEventListener('touchend',   () => { active = false; });
        window.addEventListener('touchmove',  (e) => { if (active) moveSlider(e.touches[0].pageX); });

        container.addEventListener('click', (e) => {
            if (e.target === handle || handle.contains(e.target)) return;
            moveSlider(e.pageX);
        });
    }

    // -----------------------------------------------------------------------
    // 9. VIEW MODE TOGGLE
    // -----------------------------------------------------------------------
    modeSlider.addEventListener('click', () => {
        modeSide.classList.remove('active');
        modeSlider.classList.add('active');
        sideViewer.classList.add('hidden');
        sliderViewer.classList.remove('hidden');
        setTimeout(initSplitSlider, 50);
    });

    modeSide.addEventListener('click', () => {
        modeSlider.classList.remove('active');
        modeSide.classList.add('active');
        sliderViewer.classList.add('hidden');
        sideViewer.classList.remove('hidden');
    });

    // -----------------------------------------------------------------------
    // 10. BOOT
    // -----------------------------------------------------------------------
    fetchModelStatus();
});

// =============================================================================
// PIPELINE TAB — SELF-CONTAINED MODULE
// =============================================================================
(function PipelineTab() {

    // -------------------------------------------------------------------------
    // DOM References
    // -------------------------------------------------------------------------
    const tabNafnet   = document.getElementById('tab-nafnet');
    const tabPipeline = document.getElementById('tab-pipeline');
    const tabIndicator = document.getElementById('tab-indicator');
    const panelNafnet  = document.getElementById('panel-nafnet');
    const panelPipeline = document.getElementById('panel-pipeline');

    // Pipeline sidebar
    const plUploadZone      = document.getElementById('pl-upload-zone');
    const plFileInput       = document.getElementById('pl-file-input');
    const plPreviewContainer = document.getElementById('pl-upload-preview-container');
    const plPreview         = document.getElementById('pl-upload-preview');
    const plBtnRemove       = document.getElementById('pl-btn-remove-upload');
    const plBtnProcess      = document.getElementById('pl-btn-process');
    const plTestGallery     = document.getElementById('pl-test-gallery');

    // Pipeline viewport states
    const plStateEmpty      = document.getElementById('pl-state-empty');
    const plStateProcessing = document.getElementById('pl-state-processing');
    const plStateResult     = document.getElementById('pl-state-result');

    // Pipeline log steps
    const plLogs = [1,2,3,4,5,6,7,8,9].map(i => document.getElementById(`pl-log-${i}`));

    // Pipeline result elements
    const plImgAfter      = document.getElementById('pl-img-after');
    const plImgBefore     = document.getElementById('pl-img-before');
    const plImgAfterSide  = document.getElementById('pl-img-after-side');
    const plImgBeforeSide = document.getElementById('pl-img-before-side');
    const plBtnDownload   = document.getElementById('pl-btn-download');

    const plModeSlider    = document.getElementById('pl-mode-slider');
    const plModeSide      = document.getElementById('pl-mode-side');
    const plSliderViewer  = document.getElementById('pl-slider-viewer');
    const plSideViewer    = document.getElementById('pl-side-viewer');

    // Pipeline step toggle checkboxes
    const plEnableFft     = document.getElementById('pl-enable-fft');
    const plEnableMotion  = document.getElementById('pl-enable-motion');
    const plEnableDefocus = document.getElementById('pl-enable-defocus');
    const plEnableWavelet = document.getElementById('pl-enable-wavelet');
    const plEnableNafnet  = document.getElementById('pl-enable-nafnet');
    const plEnableEsrgan  = document.getElementById('pl-enable-esrgan');
    const plEnableSharpen = document.getElementById('pl-enable-sharpen');

    // -------------------------------------------------------------------------
    // State
    // -------------------------------------------------------------------------
    let plSelectedFile      = null;
    let plSelectedTestImage = null;
    let plSliderInit        = false;
    let plResizeObserver    = null;

    // -------------------------------------------------------------------------
    // 1. TAB SWITCHING
    // -------------------------------------------------------------------------
    function positionIndicator(btn) {
        tabIndicator.style.left  = btn.offsetLeft + 'px';
        tabIndicator.style.width = btn.offsetWidth + 'px';
    }

    // Initial position
    requestAnimationFrame(() => positionIndicator(tabNafnet));

    tabNafnet.addEventListener('click', () => {
        tabNafnet.classList.add('active');
        tabPipeline.classList.remove('active');
        panelNafnet.classList.remove('hidden');
        panelPipeline.classList.add('hidden');
        tabIndicator.classList.remove('pipeline-active');
        positionIndicator(tabNafnet);
    });

    tabPipeline.addEventListener('click', () => {
        tabPipeline.classList.add('active');
        tabNafnet.classList.remove('active');
        panelPipeline.classList.remove('hidden');
        panelNafnet.classList.add('hidden');
        tabIndicator.classList.add('pipeline-active');
        positionIndicator(tabPipeline);
    });

    // -------------------------------------------------------------------------
    // 2. PIPELINE MODEL STATUS
    // -------------------------------------------------------------------------
    async function fetchPipelineStatus() {
        try {
            const res  = await fetch('/api/pipeline_status');
            const data = await res.json();
            const m    = data.models;

            const available = [m.motion, m.defocus, m.nafnet, m.esrgan].filter(x => x && x.available).length;
            const total     = 4;

            const descEl   = document.getElementById('pl-model-desc');
            const statusEl = document.getElementById('pl-model-status');

            descEl.textContent = `${available}/${total} AI models ready · ${data.is_gpu ? 'GPU' : 'CPU'} mode — 9-stage pipeline`;

            if (available === total) {
                statusEl.className = 'model-info-status loaded';
                statusEl.innerHTML = '<i class="fa-solid fa-circle-check"></i> All Ready';
            } else if (available > 0) {
                statusEl.className = 'model-info-status unavailable';
                statusEl.innerHTML = `<i class="fa-solid fa-triangle-exclamation"></i> ${available}/${total}`;
            } else {
                statusEl.className = 'model-info-status unavailable';
                statusEl.innerHTML = '<i class="fa-solid fa-circle-xmark"></i> Missing';
            }

            // Update step toggles availability visual
            if (!m.motion.available)  _markStepUnavailable(plEnableMotion,  'Model missing');
            if (!m.defocus.available) _markStepUnavailable(plEnableDefocus, 'Model missing');
            if (!m.nafnet.available)  _markStepUnavailable(plEnableNafnet,  'Model missing');
            if (!m.esrgan.available)  _markStepUnavailable(plEnableEsrgan,  'Model missing');
            if (m.wavelet && !m.wavelet.available) _markStepUnavailable(plEnableWavelet, 'PyWavelets not installed — run: pip install PyWavelets');

        } catch (e) {
            console.warn('[Pipeline] Could not fetch pipeline status', e);
        }
    }

    function _markStepUnavailable(checkbox, msg) {
        if (!checkbox) return;
        checkbox.checked  = false;
        checkbox.disabled = true;
        checkbox.closest('.pipeline-step-toggle').style.opacity = '0.45';
        checkbox.closest('.pipeline-step-toggle').title = msg;
    }

    fetchPipelineStatus();

    // -------------------------------------------------------------------------
    // 3. PIPELINE SETUP
    // -------------------------------------------------------------------------
    plUploadZone.addEventListener('click', (e) => {
        if (e.target === plFileInput) return;
        if (e.target === plBtnRemove || plBtnRemove.contains(e.target)) return;
        if (!plSelectedFile && !plSelectedTestImage) plFileInput.click();
    });

    plFileInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files[0]) plHandleFile(e.target.files[0]);
    });

    ['dragenter', 'dragover'].forEach(ev => {
        plUploadZone.addEventListener(ev, (e) => {
            e.preventDefault(); e.stopPropagation();
            plUploadZone.classList.add('dragover');
        });
    });

    ['dragleave', 'drop'].forEach(ev => {
        plUploadZone.addEventListener(ev, (e) => {
            e.preventDefault(); e.stopPropagation();
            plUploadZone.classList.remove('dragover');
        });
    });

    plUploadZone.addEventListener('drop', (e) => {
        if (e.dataTransfer.files && e.dataTransfer.files[0]) plHandleFile(e.dataTransfer.files[0]);
    });

    function plHandleFile(file) {
        if (!file.type.match('image.*')) { alert('Please select a valid image file.'); return; }
        plSelectedFile      = file;
        plSelectedTestImage = null;
        document.querySelectorAll('#pl-test-gallery .gallery-item').forEach(i => i.classList.remove('active'));
        const reader = new FileReader();
        reader.onload = (e) => {
            plPreview.src = e.target.result;
            plPreviewContainer.classList.remove('hidden');
            plEnableProcessBtn();
        };
        reader.readAsDataURL(file);
    }

    plBtnRemove.addEventListener('click', (e) => {
        e.preventDefault(); e.stopPropagation();
        plClearSelection();
    });

    function plClearSelection() {
        plSelectedFile      = null;
        plSelectedTestImage = null;
        plFileInput.value   = '';
        plPreview.src       = '#';
        plPreviewContainer.classList.add('hidden');
        plDisableProcessBtn();
        document.querySelectorAll('#pl-test-gallery .gallery-item').forEach(i => i.classList.remove('active'));
    }

    function plEnableProcessBtn()  { plBtnProcess.classList.remove('disabled'); plBtnProcess.removeAttribute('disabled'); }
    function plDisableProcessBtn() { plBtnProcess.classList.add('disabled'); plBtnProcess.setAttribute('disabled', 'true'); }

    // -------------------------------------------------------------------------
    // 4. PIPELINE TEST GALLERY
    // -------------------------------------------------------------------------
    async function plLoadTestImages() {
        // Feature removed
    }

    function plSelectTestImage(el, imgName) {
        plSelectedFile      = null;
        plSelectedTestImage = imgName;
        document.querySelectorAll('#pl-test-gallery .gallery-item').forEach(i => i.classList.remove('active'));
        el.classList.add('active');
        plPreview.src = `/test_images/${imgName}`;
        plPreviewContainer.classList.remove('hidden');
        plEnableProcessBtn();
    }

    plLoadTestImages();

    // -------------------------------------------------------------------------
    // 5. PIPELINE STATE MANAGEMENT
    // -------------------------------------------------------------------------
    function plShowState(state) {
        plStateEmpty.classList.add('hidden');
        plStateProcessing.classList.add('hidden');
        plStateResult.classList.add('hidden');
        if (state === 'empty')      plStateEmpty.classList.remove('hidden');
        if (state === 'processing') plStateProcessing.classList.remove('hidden');
        if (state === 'result')     plStateResult.classList.remove('hidden');
    }

    // -------------------------------------------------------------------------
    // 6. PIPELINE LOG ANIMATION
    // -------------------------------------------------------------------------
    const STEP_NAMES = ['preprocess','fft_detect','motion','defocus','wavelet','nafnet','diffbir','esrgan','sharpen','postprocess'];

    // Timing budgets for the animated preview (ms per step, totally visual)
    const STEP_DELAYS = [200, 300, 1200, 1200, 300, 1000, 200, 1500, 400, 300];

    function resetPipelineLogs() {
        plLogs.forEach((el, i) => {
            el.className = 'log-item pl-log-step';
            const badge = el.querySelector('.pl-step-badge');
            const icon  = el.querySelector('i');
            if (badge) { badge.className = 'pl-step-badge'; }
            if (icon)  { icon.className  = 'fa-regular fa-circle'; }
        });
    }

    function setPlLogActive(idx) {
        if (!plLogs[idx]) return;
        plLogs[idx].classList.add('active');
        const icon = plLogs[idx].querySelector('i');
        if (icon) icon.className = 'fa-solid fa-circle-notch fa-spin';
    }

    function setPlLogDone(idx, status) {
        if (!plLogs[idx]) return;
        plLogs[idx].classList.remove('active');
        plLogs[idx].classList.add(status === 'ok' ? 'success' : status === 'skipped' ? 'skipped' : 'error');
        const icon = plLogs[idx].querySelector('i');
        if (icon) {
            icon.className = status === 'ok'      ? 'fa-solid fa-circle-check'
                           : status === 'skipped' ? 'fa-solid fa-minus-circle'
                           :                        'fa-solid fa-circle-xmark';
        }
    }

    function animatePipelineLogs(resolve) {
        resetPipelineLogs();
        setPlLogActive(0); // preprocess
        let elapsed = 0;
        let stepIdx = 0;
        const timer = setInterval(() => {
            elapsed += 100;
            let budget = 0;
            for (let i = 0; i <= stepIdx; i++) budget += STEP_DELAYS[i];
            if (elapsed >= budget && stepIdx < 8) {
                setPlLogDone(stepIdx, 'ok');
                stepIdx++;
                setPlLogActive(stepIdx);
            }
        }, 100);
        return timer;
    }

    // -------------------------------------------------------------------------
    // 7. PROCESS BUTTON
    // -------------------------------------------------------------------------
    plBtnProcess.addEventListener('click', async () => {
        if (!plSelectedFile && !plSelectedTestImage) return;

        plShowState('processing');
        resetPipelineLogs();
        setPlLogActive(0);

        const formData = new FormData();
        if (plSelectedFile)           formData.append('image',      plSelectedFile);
        else if (plSelectedTestImage) formData.append('test_image', plSelectedTestImage);

        formData.append('enable_fft_detect',  plEnableFft     ? plEnableFft.checked     : true);
        formData.append('enable_motion',       plEnableMotion  ? plEnableMotion.checked  : true);
        formData.append('enable_defocus',      plEnableDefocus ? plEnableDefocus.checked : true);
        formData.append('enable_wavelet',      plEnableWavelet ? plEnableWavelet.checked : true);
        formData.append('enable_nafnet',       plEnableNafnet  ? plEnableNafnet.checked  : true);
        formData.append('enable_diffbir',      false);
        formData.append('enable_esrgan',       plEnableEsrgan  ? plEnableEsrgan.checked  : true);
        formData.append('enable_sharpen',      plEnableSharpen ? plEnableSharpen.checked : true);
        formData.append('enable_lab_correct',  true);

        const logTimer = animatePipelineLogs();

        try {
            const res  = await fetch('/api/pipeline_deblur', { method: 'POST', body: formData });
            const data = await res.json();
            clearInterval(logTimer);

            if (data.success) {
                // Show all steps done based on real statuses
                STEP_NAMES.forEach((key, idx) => {
                    const st = data.step_statuses[key] || 'ok';
                    setPlLogDone(idx, st);
                });
                setTimeout(() => plDisplayResults(data), 400);
            } else {
                plLogs.forEach((_, i) => setPlLogDone(i, 'error'));
                setTimeout(() => {
                    plShowState('empty');
                    alert(`Pipeline Error: ${data.error || 'Unknown error'}`);
                }, 600);
            }
        } catch (err) {
            clearInterval(logTimer);
            plLogs.forEach((_, i) => setPlLogDone(i, 'error'));
            setTimeout(() => {
                plShowState('empty');
                alert(`Network or server error: ${err.message}`);
            }, 400);
        }
    });

    // -------------------------------------------------------------------------
    // 8. DISPLAY RESULTS
    // -------------------------------------------------------------------------
    const STEP_LABELS = {
        preprocess:  'Pre-process',
        fft_detect:  'FFT Blur Detection',
        motion:      'Motion Deblur',
        defocus:     'Defocus Deblur',
        wavelet:     'Wavelet HF Boost',
        nafnet:      'NAFNet Cleanup',
        diffbir:     'DiffBIR Diffusion',
        esrgan:      'Texture Recovery',
        sharpen:     'Edge Sharpen',
        postprocess: 'Post-process + LAB',
    };

    function plDisplayResults(data) {
        const t   = Date.now();
        const inp = `${data.input_url}?t=${t}`;
        const out = `${data.output_url}?t=${t}`;

        plImgBefore.src     = inp;
        plImgAfter.src      = out;
        plImgBeforeSide.src = inp;
        plImgAfterSide.src  = out;

        plBtnDownload.href     = out;
        plBtnDownload.download = `pipeline_${data.stats.out_w}x${data.stats.out_h}.png`;

        // Summary stats
        document.getElementById('pl-stat-total').textContent    = `${data.total_time}s`;
        document.getElementById('pl-stat-device').textContent   = data.stats.device;
        document.getElementById('pl-stat-input-res').textContent  = `${data.stats.orig_w}×${data.stats.orig_h}`;
        document.getElementById('pl-stat-output-res').textContent = `${data.stats.out_w}×${data.stats.out_h}`;
        document.getElementById('pl-stat-filesize').textContent = `${data.stats.orig_size_kb}→${data.stats.out_size_kb} KB`;

        const stepsOk = Object.values(data.step_statuses).filter(s => s === 'ok').length;
        document.getElementById('pl-stat-steps').textContent = `${stepsOk}/10 executed`;

        // Blur type badge
        const blurTypeEl = document.getElementById('pl-stat-blurtype');
        if (blurTypeEl && data.blur_type && data.blur_type !== 'unknown') {
            const confidence = Math.round((data.blur_confidence || 0) * 100);
            const blurEmoji = data.blur_type === 'motion' ? '↔' : data.blur_type === 'defocus' ? '◎' : '⊕';
            blurTypeEl.textContent = `${blurEmoji} ${data.blur_type} (${confidence}%)`;
        } else if (blurTypeEl) {
            blurTypeEl.textContent = 'N/A';
        }

        // Step breakdown table
        const breakdown = document.getElementById('pl-step-breakdown');
        breakdown.innerHTML = '';

        const orderedSteps = ['preprocess','fft_detect','motion','defocus','wavelet','nafnet','diffbir','esrgan','sharpen','postprocess'];
        const stepNums = {
            preprocess: 1, fft_detect: 2, motion: 3, defocus: 4,
            wavelet: 5, nafnet: 6, diffbir: 7, esrgan: 8, sharpen: 9, postprocess: 10
        };

        orderedSteps.forEach(key => {
            const status  = data.step_statuses[key] || 'ok';
            const msg     = data.step_messages[key] || '';
            const timing  = data.step_timings[key] || 0;
            const num     = stepNums[key];
            const label   = STEP_LABELS[key];
            const isFast  = timing < 1.0;

            const statusIcon = status === 'ok'      ? '<i class="fa-solid fa-check step-row-status-icon ok"></i>'
                             : status === 'skipped' ? '<i class="fa-solid fa-minus step-row-status-icon skipped"></i>'
                             :                        '<i class="fa-solid fa-xmark step-row-status-icon error"></i>';

            const row = document.createElement('div');
            row.className = 'step-row';
            row.innerHTML = `
                <div class="step-row-num ${status}">${num}</div>
                <div class="step-row-name">${label}</div>
                <div class="step-row-msg">${msg}</div>
                ${statusIcon}
                <div class="step-row-time ${isFast && status === 'ok' ? 'fast' : ''}">${timing > 0 ? timing + 's' : '—'}</div>
            `;
            breakdown.appendChild(row);
        });

        plShowState('result');
        plImgAfter.onload = () => plInitSlider();
    }

    // -------------------------------------------------------------------------
    // 9. PIPELINE SPLIT SLIDER
    // -------------------------------------------------------------------------
    function plInitSlider() {
        const container     = document.getElementById('pl-split-container');
        const beforeWrapper = document.getElementById('pl-before-wrapper');
        const handle        = document.getElementById('pl-split-handle');
        if (!container || !beforeWrapper || !handle) return;

        beforeWrapper.style.width = '50%';
        handle.style.left         = '50%';

        function moveSlider(x) {
            const rect = container.getBoundingClientRect();
            let pos    = ((x - rect.left) / rect.width) * 100;
            pos        = Math.max(0, Math.min(100, pos));
            beforeWrapper.style.width = `${pos}%`;
            handle.style.left         = `${pos}%`;
        }

        function adjustOverlay() {
            const rect = plImgAfter.getBoundingClientRect();
            plImgBefore.style.width  = `${rect.width}px`;
            plImgBefore.style.height = `${rect.height}px`;
        }

        if (plResizeObserver) plResizeObserver.disconnect();
        plResizeObserver = new ResizeObserver(adjustOverlay);
        plResizeObserver.observe(plImgAfter);
        adjustOverlay();

        if (plSliderInit) return;
        plSliderInit = true;

        let active = false;
        handle.addEventListener('mousedown', () => { active = true; });
        window.addEventListener('mouseup',   () => { active = false; });
        window.addEventListener('mousemove', (e) => { if (active) moveSlider(e.pageX); });

        handle.addEventListener('touchstart', () => { active = true; });
        window.addEventListener('touchend',   () => { active = false; });
        window.addEventListener('touchmove',  (e) => { if (active) moveSlider(e.touches[0].pageX); });

        container.addEventListener('click', (e) => {
            if (e.target === handle || handle.contains(e.target)) return;
            moveSlider(e.pageX);
        });
    }

    // -------------------------------------------------------------------------
    // 10. VIEW MODE TOGGLE
    // -------------------------------------------------------------------------
    plModeSlider.addEventListener('click', () => {
        plModeSide.classList.remove('active');
        plModeSlider.classList.add('active');
        plSideViewer.classList.add('hidden');
        plSliderViewer.classList.remove('hidden');
        setTimeout(plInitSlider, 50);
    });

    plModeSide.addEventListener('click', () => {
        plModeSlider.classList.remove('active');
        plModeSide.classList.add('active');
        plSliderViewer.classList.add('hidden');
        plSideViewer.classList.remove('hidden');
    });

})(); // end PipelineTab IIFE

