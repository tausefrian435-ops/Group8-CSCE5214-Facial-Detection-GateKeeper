document.addEventListener("DOMContentLoaded", () => {
    const panels = document.querySelectorAll(".panel");

    panels.forEach((panel) => {
        const canvas = document.createElement("canvas");
        canvas.className = "panel-matrix-canvas";
        
        canvas.style.position = "absolute";
        canvas.style.top = "0";
        canvas.style.left = "0";
        canvas.style.width = "100%";
        canvas.style.height = "100%";
        canvas.style.zIndex = "0";
        canvas.style.pointerEvents = "none";
        canvas.style.opacity = "0.25";

        panel.style.position = "relative";
        panel.style.overflow = "hidden";
        panel.prepend(canvas);

        const ctx = canvas.getContext("2d");

        let width = canvas.width = panel.clientWidth;
        let height = canvas.height = panel.clientHeight;

        window.addEventListener("resize", () => {
            width = canvas.width = panel.clientWidth;
            height = canvas.height = panel.clientHeight;
        });

        const chars = "ｦｱｳｴｵｶｷｹｺｻｼｽｾｿﾀﾂﾃﾅﾆﾇﾈﾊﾋﾎﾏﾐﾑﾒﾓﾔﾕﾗﾘﾜ1234567890ABCDEF";
        const fontSize = 14;
        const columns = Math.floor(width / fontSize);
        const drops = Array(columns).fill(1);

        function draw() {
            ctx.fillStyle = "rgba(0, 0, 0, 0.08)";
            ctx.fillRect(0, 0, width, height);

            ctx.fillStyle = "#00FF41";
            ctx.font = `${fontSize}px monospace`;

            for (let i = 0; i < drops.length; i++) {
                const text = chars.charAt(Math.floor(Math.random() * chars.length));
                ctx.fillText(text, i * fontSize, drops[i] * fontSize);

                if (drops[i] * fontSize > height && Math.random() > 0.975) {
                    drops[i] = 0;
                }
                drops[i]++;
            }

            // Controls animation fall speed
            setTimeout(() => {
                requestAnimationFrame(draw);
            }, 60);
        }

        draw();
    });
});