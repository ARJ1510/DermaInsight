/* DermaInsight — Client-side JavaScript */
document.addEventListener('DOMContentLoaded', () => {
    initThemeToggle();
    initFlashMessages();
    initUploadZone();
    initRoleSelector();
    initDoctorCodeToggle();
    initPredictionBars();
    initProfileDropdown();
    initDeleteConfirmInput();
    initImageToggle();
    initMobileMenu();
    initCardAnimations();
});

/* --- Dark / Light Mode --- */
function initThemeToggle() {
    const btn = document.getElementById('theme-toggle');
    if (!btn) return;
    const saved = localStorage.getItem('derma-theme');
    if (saved) document.documentElement.setAttribute('data-theme', saved);
    btn.addEventListener('click', () => {
        const current = document.documentElement.getAttribute('data-theme');
        const next = current === 'dark' ? 'light' : 'dark';
        document.documentElement.setAttribute('data-theme', next);
        localStorage.setItem('derma-theme', next);
    });
}

/* --- Flash Messages: auto-dismiss --- */
function initFlashMessages() {
    document.querySelectorAll('.flash-msg').forEach((msg, i) => {
        setTimeout(() => {
            msg.style.opacity = '0';
            msg.style.transform = 'translateY(-10px)';
            setTimeout(() => msg.remove(), 300);
        }, 5000 + i * 500);
    });
}

/* --- Mobile Menu --- */
function initMobileMenu() {
    const btn = document.getElementById('mobile-menu-btn');
    const links = document.querySelector('.navbar-links');
    if (!btn || !links) return;
    btn.addEventListener('click', () => {
        links.classList.toggle('mobile-open');
        btn.classList.toggle('active');
    });
}

/* --- Drag & Drop Upload --- */
function initUploadZone() {
    const zone = document.getElementById('upload-zone');
    const input = document.getElementById('image-input');
    const preview = document.getElementById('image-preview');
    const previewImg = document.getElementById('preview-img');
    const fileName = document.getElementById('file-name');
    const submitBtn = document.getElementById('submit-btn');
    const form = zone ? zone.closest('form') : null;

    if (!zone || !input) return;

    zone.addEventListener('click', () => input.click());
    zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('dragover'); });
    zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
    zone.addEventListener('drop', e => {
        e.preventDefault();
        zone.classList.remove('dragover');
        if (e.dataTransfer.files.length) {
            input.files = e.dataTransfer.files;
            handleFileSelect(input.files[0]);
        }
    });
    input.addEventListener('change', () => { if (input.files.length) handleFileSelect(input.files[0]); });

    function handleFileSelect(file) {
        if (!file.type.startsWith('image/')) { alert('Please select a valid image file.'); return; }
        if (fileName) fileName.textContent = file.name;
        if (preview && previewImg) {
            const reader = new FileReader();
            reader.onload = e => { previewImg.src = e.target.result; preview.style.display = 'block'; };
            reader.readAsDataURL(file);
        }
        if (submitBtn) { submitBtn.style.display = 'inline-flex'; submitBtn.classList.add('visible'); }
    }

    // Loading state on submit
    if (form) {
        form.addEventListener('submit', () => {
            if (!input.files.length) return;
            const overlay = document.createElement('div');
            overlay.className = 'upload-loading';
            overlay.innerHTML = '<div class="spinner"></div><div class="loading-text">Analyzing skin image...</div><div class="loading-sub">This may take a few moments</div>';
            document.body.appendChild(overlay);
            if (submitBtn) { submitBtn.disabled = true; submitBtn.textContent = 'Analyzing...'; }
        });
    }
}

/* --- Role Selector (Register Page) --- */
function initRoleSelector() {
    document.querySelectorAll('.role-option').forEach(opt => {
        opt.addEventListener('click', () => {
            document.querySelectorAll('.role-option').forEach(o => o.classList.remove('selected'));
            opt.classList.add('selected');
            const radio = opt.querySelector('input[type="radio"]');
            if (radio) radio.checked = true;
        });
    });
}

/* --- Doctor Registration Code --- */
function initDoctorCodeToggle() {
    const group = document.getElementById('doctor-code-group');
    const input = document.getElementById('doctor_code');
    const radios = document.querySelectorAll('input[name="role"]');
    if (!group || !input || !radios.length) return;
    function sync() {
        const selected = document.querySelector('input[name="role"]:checked');
        const doctorSelected = selected && selected.value === 'doctor';
        group.style.display = doctorSelected ? 'block' : 'none';
        input.required = doctorSelected;
        if (!doctorSelected) input.value = '';
    }
    radios.forEach(radio => radio.addEventListener('change', sync));
    sync();
}

/* --- Animate Prediction Bars --- */
function initPredictionBars() {
    const observer = new IntersectionObserver(entries => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                const bar = entry.target;
                const width = bar.dataset.width;
                setTimeout(() => { bar.style.width = width + '%'; }, 150);
                observer.unobserve(bar);
            }
        });
    }, { threshold: 0.1 });
    document.querySelectorAll('.pred-bar-fill, .confidence-fill').forEach(bar => {
        bar.style.width = '0%';
        observer.observe(bar);
    });
}

/* --- Profile Dropdown --- */
function initProfileDropdown() {
    const trigger = document.getElementById('profile-trigger');
    const menu = document.getElementById('dropdown-menu');
    if (!trigger || !menu) return;
    trigger.addEventListener('click', e => { e.stopPropagation(); menu.classList.contains('open') ? closeDropdown() : openDropdown(); });
    document.addEventListener('click', e => { if (!trigger.contains(e.target) && !menu.contains(e.target)) closeDropdown(); });
    document.addEventListener('keydown', e => { if (e.key === 'Escape') closeDropdown(); });
    function openDropdown() { menu.classList.add('open'); trigger.classList.add('open'); trigger.setAttribute('aria-expanded', 'true'); }
    function closeDropdown() { menu.classList.remove('open'); trigger.classList.remove('open'); trigger.setAttribute('aria-expanded', 'false'); }
    window._closeProfileDropdown = closeDropdown;
}

/* --- Delete Account Confirmation --- */
function initDeleteConfirmInput() {
    const input = document.getElementById('delete-confirm-text');
    const btn = document.getElementById('delete-account-btn');
    if (!input || !btn) return;
    input.addEventListener('input', () => {
        const isValid = input.value.trim().toUpperCase() === 'DELETE';
        btn.disabled = !isValid;
        btn.style.opacity = isValid ? '1' : '0.5';
    });
}

/* --- Image Toggle (Original / Grad-CAM) --- */
function initImageToggle() {
    document.querySelectorAll('.image-toggle').forEach(toggle => {
        toggle.querySelectorAll('button').forEach(btn => {
            btn.addEventListener('click', () => {
                const target = btn.dataset.target;
                const wrap = toggle.closest('.image-toggle-wrap');
                toggle.querySelectorAll('button').forEach(b => b.classList.remove('active'));
                btn.classList.add('active');
                wrap.querySelectorAll('.toggle-image').forEach(img => img.classList.remove('active'));
                const targetImg = wrap.querySelector(`[data-image="${target}"]`);
                if (targetImg) targetImg.classList.add('active');
            });
        });
    });
}

/* --- Card Entrance Animations --- */
function initCardAnimations() {
    const observer = new IntersectionObserver(entries => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.style.opacity = '1';
                entry.target.style.transform = 'translateY(0)';
                observer.unobserve(entry.target);
            }
        });
    }, { threshold: 0.05, rootMargin: '0px 0px -20px 0px' });
    document.querySelectorAll('.card, .stat-card, .timeline-item').forEach((el, i) => {
        el.style.opacity = '0';
        el.style.transform = 'translateY(20px)';
        el.style.transition = `opacity 0.5s ease ${i * 0.05}s, transform 0.5s ease ${i * 0.05}s, box-shadow 0.3s, border-color 0.3s`;
        observer.observe(el);
    });
}

/* --- Modals --- */
function showDeleteModal(type) {
    if (window._closeProfileDropdown) window._closeProfileDropdown();
    const modalId = type === 'account' ? 'delete-account-modal' : 'delete-modal';
    const modal = document.getElementById(modalId);
    if (modal) {
        modal.style.display = 'flex';
        const confirmInput = document.getElementById('delete-confirm-text');
        const confirmBtn = document.getElementById('delete-account-btn');
        if (confirmInput) confirmInput.value = '';
        if (confirmBtn) { confirmBtn.disabled = true; confirmBtn.style.opacity = '0.5'; }
    }
}
function hideDeleteModal() { document.querySelectorAll('.modal-overlay').forEach(m => m.style.display = 'none'); }
function showAboutModal() {
    if (window._closeProfileDropdown) window._closeProfileDropdown();
    const modal = document.getElementById('about-modal');
    if (modal) modal.style.display = 'flex';
}
function hideAboutModal() { const m = document.getElementById('about-modal'); if (m) m.style.display = 'none'; }

document.addEventListener('keydown', e => { if (e.key === 'Escape') { hideDeleteModal(); hideAboutModal(); } });
document.addEventListener('click', e => { if (e.target.classList.contains('modal-overlay')) { hideDeleteModal(); hideAboutModal(); } });
