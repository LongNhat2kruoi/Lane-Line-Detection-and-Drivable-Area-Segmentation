const el = id => document.getElementById(id);
const samples = [...document.querySelectorAll('[data-key]')];
const video = el('video'), save = el('save'), statusBox = el('status');
el('slider').oninput = e => el('compare').style.setProperty('--split', e.target.value + '%');
el('upload').onclick = () => el('file').click();
el('file').onchange = e => {
    const file = e.target.files[0];
    if (file) run(null, file);
    e.target.value = '';
};
samples.forEach(btn => btn.onclick = () => run(btn));

async function run(button, file) {
    const body = new FormData();
    if (file) body.append('file', file);
    else body.append('sample', button.dataset.key);
    samples.forEach(b => b.setAttribute('aria-pressed', b === button));
    const controls = [...samples, el('upload')];
    controls.forEach(b => b.disabled = true);
    video.pause();
    if (video.src) URL.revokeObjectURL(video.src);
    video.removeAttribute('src');
    video.hidden = save.hidden = el('compare').hidden = el('metrics').hidden = true;
    el('note').textContent = '';
    statusBox.hidden = false;
    statusBox.textContent = 'Đang phân tích…';
    try {
        const response = await fetch('/infer', {method:'POST', body, headers:{'X-Road-Demo':'1'}});
        if (!response.ok) throw Error(response.status === 413 ? 'Tệp quá lớn. Hãy chọn tệp dưới 100 MB.' :
            'Không xử lý được tệp. Kiểm tra định dạng và thử lại.');
        if (response.headers.get('content-type').startsWith('video/')) {
            video.src = save.href = URL.createObjectURL(await response.blob());
            save.download = 'lanescope.mp4';
            video.hidden = false;
            el('note').textContent = 'Kết quả hiển thị trên từng khung hình. Video xuất không có âm thanh.';
        } else {
            const data = await response.json();
            el('original').src = data.original;
            el('result').src = save.href = data.result;
            save.download = 'lanescope.jpg';
            el('coverage').textContent = data.coverage.toFixed(1) + '%';
            const [radius,offset] = data.fit || [];
            el('radius').textContent = data.fit ? (radius > 9999 ? '> 9999' : Math.round(radius)) + ' m' : '—';
            el('offset').textContent = data.fit ? (offset > 0 ? '+' : '') + offset.toFixed(2) + ' m' : '—';
            el('note').textContent = data.fit ? 'Độ lệch dương khi tâm ảnh nằm bên phải tâm làn.' :
                'Chưa xác định đủ hai biên làn để ước lượng hình học.';
            el('compare').hidden = el('metrics').hidden = false;
        }
        save.hidden = false;
        statusBox.hidden = true;
    } catch (err) {
        statusBox.textContent = err.message;
    } finally {
        controls.forEach(b => b.disabled = false);
    }
}
if (samples.length) run(samples[0]);
