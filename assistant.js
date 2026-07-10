function openGeneralAssistant() {
    let modal = document.getElementById('generalAssistantModal');
    if (!modal) {
        modal = document.createElement('div');
        modal.id = 'generalAssistantModal';
        modal.className = 'summary-modal';
        modal.style.cssText = 'display: none; position: fixed; top: 0; left: 0; width: 100%; height: 100%; background: rgba(0,0,0,0.5); justify-content: center; align-items: center; z-index: 10000;';
        modal.innerHTML = `
            <div class="modal-content" style="background: white; padding: 24px; border-radius: 12px; max-width: 500px; width: 90%; position: relative; box-shadow: 0 10px 25px rgba(0,0,0,0.15);">
                <button class="close-btn" onclick="closeGeneralAssistant()" style="position: absolute; top: 12px; right: 16px; border: none; background: none; font-size: 24px; cursor: pointer; color: #64748b;">&times;</button>
                <div class="modal-header" style="display: flex; align-items: center; gap: 12px; border-bottom: 1px solid #e2e8f0; padding-bottom: 12px; margin-bottom: 16px; justify-content: flex-start; text-align: left;">
                    <img src="/robot_assistant.png" style="width: 40px; height: 40px; border-radius: 50%; object-fit: cover;" alt="AI">
                    <div>
                        <h3 style="font-size: 18px; font-weight: 700; color: #0f172a; margin: 0;">Multi-Agent AI Assistant</h3>
                        <span style="font-size: 12px; color: #64748b;">General Research Helper</span>
                    </div>
                </div>
                <div id="generalChatMessages" style="max-height: 250px; overflow-y: auto; display: flex; flex-direction: column; gap: 8px; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; background: #f8fafc; margin-bottom: 12px;">
                    <div style="color: #64748b; font-size: 13px; text-align: center; padding: 8px;">
                        Hello! I am your Multi-Agent Research Assistant. Ask me any research questions!
                    </div>
                </div>
                <div style="display: flex; gap: 8px;">
                    <input type="text" id="generalChatInput" style="flex: 1; padding: 8px 12px; border: 1px solid #e2e8f0; border-radius: 6px; font-size: 13px;" placeholder="Type your question..." onkeypress="handleGeneralChatEnter(event)">
                    <button id="btnSendGeneralChat" style="margin: 0; padding: 8px 16px; font-size: 13px; font-weight: 600; cursor: pointer; border-radius: 6px; border: none; background: #6366f1; color: white;" onclick="sendGeneralChatMessage()">Send</button>
                </div>
            </div>
        `;
        document.body.appendChild(modal);
        modal.addEventListener('click', function(e) { if (e.target === modal) closeGeneralAssistant(); });
    }
    modal.style.display = 'flex';
    document.getElementById('generalChatInput').focus();
}

function closeGeneralAssistant() {
    const modal = document.getElementById('generalAssistantModal');
    if (modal) modal.style.display = 'none';
}

function handleGeneralChatEnter(event) {
    if (event.key === 'Enter') sendGeneralChatMessage();
}

async function sendGeneralChatMessage() {
    const inputEl = document.getElementById('generalChatInput');
    const question = inputEl.value.trim();
    if (!question) return;
    const chatMsgs = document.getElementById('generalChatMessages');
    if (chatMsgs.querySelector('div[style*="text-align: center"]')) chatMsgs.innerHTML = '';
    const userBubble = document.createElement('div');
    userBubble.style.cssText = 'align-self: flex-end; background: #6366f1; color: white; padding: 8px 12px; border-radius: 12px 12px 0 12px; max-width: 80%; font-size: 13px; word-break: break-word; text-align: right;';
    userBubble.innerText = question;
    chatMsgs.appendChild(userBubble);
    chatMsgs.scrollTop = chatMsgs.scrollHeight;
    inputEl.value = '';
    inputEl.disabled = true;
    const btnEl = document.getElementById('btnSendGeneralChat');
    btnEl.disabled = true;
    const typingBubble = document.createElement('div');
    typingBubble.style.cssText = 'align-self: flex-start; background: #e2e8f0; color: #0f172a; padding: 8px 12px; border-radius: 12px 12px 12px 0; font-size: 13px; font-style: italic; text-align: left;';
    typingBubble.innerText = 'Thinking...';
    chatMsgs.appendChild(typingBubble);
    chatMsgs.scrollTop = chatMsgs.scrollHeight;
    try {
        const token = localStorage.getItem('token');
        if (!token) {
            if (chatMsgs.contains(typingBubble)) chatMsgs.removeChild(typingBubble);
            const errorBubble = document.createElement('div');
            errorBubble.style.cssText = 'align-self: flex-start; background: #fef2f2; color: #ef4444; padding: 8px 12px; border-radius: 12px 12px 12px 0; font-size: 13px; text-align: left;';
            errorBubble.innerText = '⚠️ You are not logged in. Please log in to use the assistant.';
            chatMsgs.appendChild(errorBubble);
            inputEl.disabled = false;
            btnEl.disabled = false;
            inputEl.focus();
            chatMsgs.scrollTop = chatMsgs.scrollHeight;
            return;
        }
        const baseUrl = typeof API_BASE !== 'undefined' ? API_BASE : '';
        const res = await fetch(baseUrl + '/api/chat/ask', {
            method: 'POST',
            headers: { 
                'Content-Type': 'application/json', 
                'Authorization': `Bearer ${token}` 
            },
            body: JSON.stringify({ question })
        });
        if (chatMsgs.contains(typingBubble)) chatMsgs.removeChild(typingBubble);
        if (res.ok) {
            const data = await res.json();
            const aiBubble = document.createElement('div');
            aiBubble.style.cssText = 'align-self: flex-start; background: #e2e8f0; color: #0f172a; padding: 8px 12px; border-radius: 12px 12px 12px 0; max-width: 80%; font-size: 13px; word-break: break-word; position: relative; text-align: left;';
            const answerText = data.answer || "No response received.";
            aiBubble.innerText = answerText;
            const copyBtn = document.createElement('button');
            copyBtn.style.cssText = 'background: none; border: none; color: #6366f1; cursor: pointer; font-size: 11px; margin-top: 4px; display: block; padding: 2px 0;';
            copyBtn.innerText = '📋 Copy';
            copyBtn.onclick = function() {
                navigator.clipboard.writeText(answerText);
                copyBtn.innerText = '✓ Copied!';
                setTimeout(() => { copyBtn.innerText = '📋 Copy'; }, 2000);
            };
            aiBubble.appendChild(copyBtn);
            chatMsgs.appendChild(aiBubble);
        } else {
            let errorMsg = `Error ${res.status}: Failed to get response.`;
            try {
                const data = await res.json();
                if (data.detail) {
                    errorMsg = `Error ${res.status}: ${typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail)}`;
                } else if (data.message) {
                    errorMsg = `Error ${res.status}: ${data.message}`;
                }
            } catch(e) {}
            const errorBubble = document.createElement('div');
            errorBubble.style.cssText = 'align-self: flex-start; background: #fef2f2; color: #ef4444; padding: 8px 12px; border-radius: 12px 12px 12px 0; font-size: 13px; text-align: left;';
            errorBubble.innerText = errorMsg;
            console.error('[Chat] Server responded with:', res.status, errorMsg);
            chatMsgs.appendChild(errorBubble);
        }
    } catch (err) {
        console.error('[Chat] Network/JS error:', err);
        if (chatMsgs.contains(typingBubble)) chatMsgs.removeChild(typingBubble);
        const errorBubble = document.createElement('div');
        errorBubble.style.cssText = 'align-self: flex-start; background: #fef2f2; color: #ef4444; padding: 8px 12px; border-radius: 12px 12px 12px 0; font-size: 13px; text-align: left;';
        errorBubble.innerText = 'Network error: ' + (err.message || 'Could not connect to server.');
        chatMsgs.appendChild(errorBubble);
    } finally {
        inputEl.disabled = false;
        btnEl.disabled = false;
        inputEl.focus();
        chatMsgs.scrollTop = chatMsgs.scrollHeight;
    }
}
