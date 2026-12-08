(() => {
    const storage = document.querySelector('[data-storage-csrf]');
    const csrf = storage.dataset.storageCsrf;

    async function api(path, data) {
        const options = data === undefined ? {} : {
            method: 'POST',
            headers: {'Content-Type': 'application/json', 'X-Storage-CSRF': csrf},
            body: JSON.stringify(data),
        };
        const response = await fetch('/api/storage/' + path, options);
        if (!response.headers.get('Content-Type')?.includes('application/json')) {
            throw new Error('The request failed. Refresh the page and check your login.');
        }
        const body = await response.json();
        if (!response.ok) throw new Error(body.error || 'Storage request failed.');
        return body;
    }

    async function showResult(control, message, operation) {
        control.disabled = true;
        message.textContent = 'Working…';
        try {
            message.textContent = await operation();
        } catch (error) {
            message.textContent = error.message;
        } finally {
            control.disabled = false;
        }
    }

    for (const button of storage.querySelectorAll('[data-distribute]')) {
        const message = button.closest('section').querySelector('[data-job-storage-message]');
        button.addEventListener('click', () => showResult(button, message, async () => {
            const result = await api('jobs/' + encodeURIComponent(button.dataset.job), {
                provider: button.dataset.distribute,
                sermon_date: document.querySelector('#recording-date').value,
            });
            window.location.reload();
            return result.message;
        }));
    }
    if (storage.querySelector('[data-active-distribution]')) {
        setInterval(() => {
            const reviewing = storage.querySelector('.st-transfer-details[open], .st-delivery-success[open]');
            const playing = storage.querySelector('audio')?.paused === false;
            if (!reviewing && !playing && document.activeElement?.id !== 'recording-date') window.location.reload();
        }, 4000);
    }

    const forms = storage.querySelectorAll('[data-settings-group]');
    if (!forms.length) return;

    function formSettings(form) {
        const data = {};
        for (const field of form.elements) {
            if (!field.name) continue;
            const key = field.name.split('.')[1];
            data[key] = field.type === 'checkbox' ? field.checked :
                field.type === 'number' ? field.valueAsNumber : field.value;
        }
        return data;
    }

    for (const form of forms) {
        const group = form.dataset.settingsGroup;
        const message = form.querySelector('[data-settings-message]');
        const save = form.querySelector('[type="submit"]');
        const test = form.querySelector('[data-test-provider]');
        const example = form.querySelector('[data-path-example]');
        if (example) {
            const showExample = () => {
                const config = formSettings(form);
                const folder = config.directory.replaceAll('{year}', '2026')
                    .replaceAll('{month}', '12').replaceAll('{day}', '06').replace(/\/+$/, '');
                const segments = [config.prefix, folder].filter(Boolean);
                example.textContent = (group === 'drive' ? ['Selected folder', ...segments] : [...segments, 'recording.m4a']).join('/');
            };
            form.addEventListener('input', showExample);
            showExample();
        }
        let saved = JSON.stringify(formSettings(form));
        form.addEventListener('submit', event => {
            event.preventDefault();
            if (save.disabled || test?.disabled) return;
            const data = formSettings(form);
            showResult(save, message, async () => {
                const result = await api('settings/' + group, data);
                saved = JSON.stringify(data);
                return result.message;
            });
        });
        test?.addEventListener('click', () => {
            if (save.disabled) return;
            if (saved !== JSON.stringify(formSettings(form))) {
                message.textContent = 'Save this card’s changes before testing the connection.';
                return;
            }
            showResult(test, message, async () => {
                const result = await api('test/' + group, {});
                const capability = result.can_add_children === true ? ' Drive reports permission to add files.'
                    : result.can_add_children === false ? ' Drive reports no permission to add files.' : '';
                return result.message + capability;
            });
        });
    }

    const scope = document.querySelector('#archive-scope');
    const runs = document.querySelector('#storage-runs');
    const archiveMessage = document.querySelector('#archive-message');
    const runMessage = document.querySelector('#run-message');
    const counts = document.querySelector('#run-counts');
    const results = document.querySelector('#run-results');
    const files = document.querySelector('#run-files');
    const previous = document.querySelector('#run-previous');
    const next = document.querySelector('#run-next');
    const retry = document.querySelector('#run-retry');
    const operationLabels = {dry_run: 'Archive check', sync: 'Synchronisation', manifest: 'Manifest'};
    let start = 0;
    let selectedRun;

    async function refresh(selectId) {
        const previousId = selectId || runs.value;
        const data = await api('operations');
        runs.replaceChildren();
        for (const run of data.runs) {
            const label = operationLabels[run.action] + ' · ' + (run.scope || 'All years') + ' · ' +
                new Date(run.created_at).toLocaleString() + ' · ' + run.status;
            runs.add(new Option(label, run.id));
        }
        if (data.runs.some(run => run.id === previousId)) runs.value = previousId;
        else start = 0;
        if (!runs.value) return;
        const viewedId = runs.value;
        const viewedStart = start;
        const run = await api('operations/' + viewedId + '?start=' + viewedStart);
        if (viewedId !== runs.value || viewedStart !== start) return;
        selectedRun = run;
        runMessage.textContent = [run.status, run.message, run.error].filter(Boolean).join(' · ');
        retry.hidden = !['partial', 'failed'].includes(run.status);
        const report = run.report;
        counts.textContent = report ? [
            report.discovered + ' discovered', report.eligible + ' eligible',
            report.existing + ' present', report.missing + ' missing at scan time',
            report.transfer_bytes.toLocaleString() + ' bytes estimated',
            ...Object.entries(report.outcomes).filter(([status]) => status !== 'missing')
                .map(([status, count]) => count + ' ' + status.replaceAll('_', ' ')),
        ].join(' · ') : '';
        results.hidden = !report?.files.length;
        files.replaceChildren();
        for (const file of report?.files || []) {
            const row = files.insertRow();
            for (const value of [file.source, file.destination, file.size,
                [file.status.replaceAll('_', ' '), file.error].filter(Boolean).join(' · ')]) {
                row.insertCell().textContent = value ?? '—';
            }
        }
        previous.hidden = start === 0;
        next.hidden = !report || start + 100 >= report.total_rows;
    }

    async function refreshOrReport() {
        try {
            await refresh();
        } catch (error) {
            archiveMessage.textContent = error.message;
        }
    }

    function queue(control, action, archiveScope) {
        showResult(control, archiveMessage, async () => {
            const run = await api('operations', {action, scope: action === 'manifest' ? '' : archiveScope});
            start = 0;
            await refresh(run.id);
            return 'Operation queued.';
        });
    }

    for (const button of storage.querySelectorAll('[data-operation]')) {
        button.addEventListener('click', () => queue(button, button.dataset.operation, scope.value.trim()));
    }
    retry.addEventListener('click', () => queue(retry, selectedRun.action, selectedRun.scope));
    runs.addEventListener('change', () => { start = 0; refreshOrReport(); });
    previous.addEventListener('click', () => { start -= 100; refreshOrReport(); });
    next.addEventListener('click', () => { start += 100; refreshOrReport(); });
    async function monitor() {
        await refreshOrReport();
        setTimeout(monitor, 3500);
    }
    monitor();
})();
