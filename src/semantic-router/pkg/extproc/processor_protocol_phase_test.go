package extproc

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
)

// A continuation by previous_response_id sends the stored messages back with
// the phases the client or the backend gave them.
func TestStoredHistoryKeepsMessagePhases(t *testing.T) {
	var input responseapi.InputItem
	require.NoError(t, json.Unmarshal([]byte(`{"type":"message","role":"assistant","phase":"commentary","content":"I'll check."}`), &input))
	var reply responseapi.ResponseAPIResponse
	require.NoError(t, json.Unmarshal([]byte(`{"output":[{"type":"message","id":"msg_1","role":"assistant","phase":"final_answer","content":[{"type":"output_text","text":"Four.","annotations":[]}]}]}`), &reply))

	history, err := materializeStoredResponseHistory(protocolcodec.NewBuiltinEngine(), []*responseapi.StoredResponse{{
		Input: []responseapi.InputItem{input}, Output: reply.Output,
	}})
	require.NoError(t, err)
	require.Len(t, history.Messages, 2)
	require.Equal(t, "commentary", history.Messages[0].Phase)
	require.Equal(t, "final_answer", history.Messages[1].Phase)
}

// The reply the Router collects from a stream to store it keeps the phase of
// each message, whether the item starts with it or completes with it.
func TestCollectedStreamKeepsMessagePhases(t *testing.T) {
	state := &semanticResponseStreamState{items: make(map[int]*semanticStreamItem)}
	for index, phase := range []string{"commentary", "final_answer"} {
		started := llmprotocol.Event{Type: llmprotocol.EventOutputItemStarted, ItemIndex: index, ItemID: "msg", Role: llmprotocol.RoleAssistant}
		completed := llmprotocol.Event{Type: llmprotocol.EventOutputItemCompleted, ItemIndex: index}
		if index == 0 {
			started.Phase = phase
		} else {
			completed.Phase = phase
		}
		state.observe([]llmprotocol.Event{started, {Type: llmprotocol.EventOutputTextDelta, ItemIndex: index, Delta: "text"}, completed})
	}
	state.observe([]llmprotocol.Event{{Type: llmprotocol.EventResponseCompleted, ResponseID: "resp_1", StopReason: llmprotocol.StopEndTurn}})
	response, err := state.response()
	require.NoError(t, err)
	require.Len(t, response.Output, 2)
	require.Equal(t, "commentary", response.Output[0].Phase)
	require.Equal(t, "final_answer", response.Output[1].Phase)
}
