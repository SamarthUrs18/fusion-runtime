/**
 * Runs the browser client's connection handling outside a browser, for test_web.py.
 *
 *   node ended_check.js <fusion-runtime.js>
 *
 * The server says the agent ended the conversation, then closes the socket. Prints what a page is
 * told, and the same for a socket that closes with no word from the agent.
 */
const fs = require("fs");

global.window = global;
global.document = { currentScript: null };
global.location = { origin: "http://localhost:8000" };
global.WebSocket = class {
  constructor() { global.socket = this; this.readyState = 1; }
  send() {}
  close() {}
};
global.WebSocket.OPEN = 1;
(0, eval)(fs.readFileSync(process.argv[2], "utf8"));

async function conversation(messages) {
  const session = global.FusionRuntime.connect({ url: "ws://localhost:8000/v1/voice/ws" });
  const told = [];
  session.on("ended", () => told.push("ended"));
  session.on("state", (event) => told.push(event.state + (event.detail ? ": " + event.detail : "")));
  const opened = session._openSocket();
  global.socket.onopen();
  await opened;
  session.state = "live";
  messages.forEach((message) => global.socket.onmessage({ data: JSON.stringify(message) }));
  global.socket.onclose({ code: 1000, reason: "" });
  return told;
}

(async () => {
  console.log(JSON.stringify([await conversation([{ type: "ended" }]), await conversation([])]));
})();
