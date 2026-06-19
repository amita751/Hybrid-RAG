// Local counter reference to track sent questions
let totalQueriesSent = 0;

// Core Interface Messaging Event Listeners
document.getElementById('send-btn').addEventListener('click', executeUserQuery);
document.getElementById('user-input').addEventListener('keypress', function (e) {
    if (e.key === 'Enter') executeUserQuery();
});

// Primary Query Processing Stream Logic
function executeUserQuery() {
    const inputField = document.getElementById('user-input');
    const queryText = inputField.value.trim();
    if (!queryText) return;

    // Display user question on screen immediately (Right Aligned)
    addMessageToChat('User', queryText);
    inputField.value = '';

    // Increment query tracking state metrics counters
    totalQueriesSent++;
    const counterElement = document.getElementById('query-counter');
    if (counterElement) counterElement.textContent = totalQueriesSent;

    // Inject temporary AI waiting bubble to show processing activity
    const loadingId = addLoadingIndicator();

    // Dispatch networking request payload to Flask chat endpoint
    fetch('/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: queryText })
    })
    .then(response => {
        if (!response.ok) throw new Error('Network generation error.');
        return response.json();
    })
    .then(data => {
        // Strip out the waiting bubbles layout element
        removeLoadingIndicator(loadingId);
        
        // Print clean AI bubble to screen (Left Aligned with copy action)
        addMessageToChat('AI', data.response);
    })
    .catch(error => {
        console.error(error);
        removeLoadingIndicator(loadingId);
        addMessageToChat('AI', 'An unexpected generation error occurred while processing this pipeline context parameters.');
    });
}

// UI Layout Helper: Conversational Bubble Interface with Clipboard Actions
function addMessageToChat(sender, text) {
    const chatBox = document.getElementById('chat-box');
    const isBot = sender === 'AI';
    
    const wrapper = document.createElement('div');
    // Flexbox handles structural alignment (User right, AI left)
    wrapper.className = `w-full flex ${isBot ? 'justify-start' : 'justify-end'} mb-6 group animate-fade-in`;
    
    let innerHTML = '';

    if (isBot) {
        const messageId = 'msg-' + Date.now() + Math.random().toString(36).substr(2, 5);
        
        // AI Component Card: Left-aligned, dark charcoal surface background, text links
        innerHTML = `
            <div class="flex max-w-3xl items-start space-x-3 w-full">
                <div class="bg-emerald-600 text-white rounded-full w-8 h-8 flex items-center justify-center font-bold shrink-0 shadow-sm text-xs select-none">AI</div>
                <div class="flex flex-col space-y-1.5 max-w-[85%]">
                    <div id="${messageId}" class="bg-gray-800 text-gray-100 border border-gray-700/60 shadow-md rounded-2xl rounded-tl-sm px-5 py-3.5 leading-relaxed text-[15px]">
                        ${text}
                    </div>
                    <div class="pl-1">
                        <button onclick="copyMessageText('${messageId}', this)" class="text-xs text-gray-500 hover:text-gray-300 transition flex items-center space-x-1 py-0.5 px-1.5 rounded hover:bg-gray-800/60 focus:outline-none">
                            <svg class="w-3.5 h-3.5" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
                                <path stroke-linecap="round" stroke-linejoin="round" d="M8 16H6a2 2 0 01-2-2V6a2 2 0 012-2h8a2 2 0 012 2v2m-6 12h8a2 2 0 002-2v-8a2 2 0 00-2-2h-8a2 2 0 00-2 2v8a2 2 0 002 2z"></path>
                            </svg>
                            <span class="btn-text">Copy response</span>
                        </button>
                    </div>
                </div>
            </div>
        `;
    } else {
        // User Component Card: Right-aligned, solid color surface background blocks
        innerHTML = `
            <div class="flex max-w-3xl items-start space-x-3 w-full justify-end">
                <div class="bg-emerald-700 text-white shadow-md rounded-2xl rounded-br-sm px-5 py-3.5 leading-relaxed text-[15px] max-w-[85%]">
                    ${text}
                </div>
                <div class="bg-[#1e293b] border border-gray-700 text-gray-400 rounded-full w-8 h-8 flex items-center justify-center font-bold shrink-0 shadow-sm text-xs select-none">U</div>
            </div>
        `;
    }
    
    wrapper.innerHTML = innerHTML;
    chatBox.appendChild(wrapper);
    chatBox.scrollTop = chatBox.scrollHeight;
}

// Global Clipboard Action Execution Loop
function copyMessageText(messageId, buttonElement) {
    const textToCopy = document.getElementById(messageId).innerText;
    const textLabel = buttonElement.querySelector('.btn-text');
    
    navigator.clipboard.writeText(textToCopy).then(() => {
        textLabel.textContent = 'Copied!';
        buttonElement.classList.add('text-emerald-400');
        
        setTimeout(() => {
            textLabel.textContent = 'Copy response';
            buttonElement.classList.remove('text-emerald-400');
        }, 2000);
    }).catch(err => {
        console.error('Failed to copy text contents: ', err);
    });
}

// File Upload Event Controller Status Monitor Tracking Logic
document.getElementById('pdf-uploader').addEventListener('change', function(e) {
    const file = e.target.files[0];
    if (!file) return;

    const statusTracker = document.getElementById('upload-status-tracker');
    const activeDocTitle = document.getElementById('active-doc-title');
    
    // 1. Shift monitor to Processing Active phase
    statusTracker.innerHTML = `
        <span class="text-amber-400 flex items-center space-x-1.5 font-medium animate-pulse">
            <span class="inline-block animate-spin mr-1">⏳</span> 
            Processing file... Building index layers.
        </span>
    `;
    if (activeDocTitle) activeDocTitle.textContent = file.name;

    const formData = new FormData();
    formData.append('file', file);

    fetch('/upload', {
        method: 'POST',
        body: formData
    })
    .then(response => {
        if (!response.ok) throw new Error('Ingestion pipeline compiler failure.');
        return response.json();
    })
    .then(data => {
        // 2. Shift monitor status message to Confirmation Completed phase
        statusTracker.innerHTML = `
            <span class="text-emerald-400 flex items-center space-x-1 font-medium">
                <span class="mr-1">index text state ✅</span> 
                Process is done! You may ask questions.
            </span>
        `;
        
        // Auto-inject conversational stream update log confirmation message
        addMessageToChat('AI', `I have successfully processed **${file.name}**. I am ready to answer your questions!`);
    })
    .catch(error => {
        console.error(error);
        statusTracker.innerHTML = `
            <span class="text-rose-500 font-medium">
                ❌ Ingestion failure. Re-upload document.
            </span>
        `;
    });
});

// Dynamic Loader Rendering Indicators Utility Hooks
function addLoadingIndicator() {
    const chatBox = document.getElementById('chat-box');
    const wrapper = document.createElement('div');
    const id = 'loading-' + Date.now();
    
    wrapper.id = id;
    wrapper.className = "w-full flex justify-start mb-6";
    
    wrapper.innerHTML = `
        <div class="flex max-w-3xl items-end space-x-3 w-full">
            <div class="bg-emerald-600/50 text-white rounded-full w-8 h-8 flex items-center justify-center font-bold shrink-0 text-xs mb-1 select-none">AI</div>
            <div class="bg-gray-700/50 border border-gray-600/50 rounded-2xl rounded-bl-sm px-5 py-4 max-w-[85%] flex space-x-1.5 items-center shadow-sm">
                <div class="w-1.5 h-1.5 bg-gray-400 rounded-full animate-bounce" style="animation-duration: 0.6s"></div>
                <div class="w-1.5 h-1.5 bg-gray-400 rounded-full animate-bounce" style="animation-duration: 0.6s; animation-delay: 0.1s"></div>
                <div class="w-1.5 h-1.5 bg-gray-400 rounded-full animate-bounce" style="animation-duration: 0.6s; animation-delay: 0.2s"></div>
            </div>
        </div>
    `;
    
    chatBox.appendChild(wrapper);
    chatBox.scrollTop = chatBox.scrollHeight;
    return id;
}

function removeLoadingIndicator(id) {
    const indicator = document.getElementById(id);
    if (indicator) indicator.remove();
}