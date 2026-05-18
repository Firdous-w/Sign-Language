let running = false;
let outputText = "";

function startAI() {
    running = true;
    simulateAI();
}

function stopAI() {
    running = false;
}

function clearText() {
    outputText = "";
    document.getElementById("output").innerText = "--";
}

// 👉 demo simulation (later Python se connect karna)
function simulateAI() {
    if (!running) return;

    let letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    let randomLetter = letters[Math.floor(Math.random() * letters.length)];

    document.getElementById("output").innerText = randomLetter;

    setTimeout(simulateAI, 1000);
}