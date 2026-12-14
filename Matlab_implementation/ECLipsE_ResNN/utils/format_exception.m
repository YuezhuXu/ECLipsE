function message = format_exception(exception)
%FORMAT_EXCEPTION Include the first stack location in an error message.

message = exception.message;
if ~isempty(exception.stack)
    message = sprintf('%s [%s line %d]', ...
        exception.message, exception.stack(1).name, exception.stack(1).line);
end
end
